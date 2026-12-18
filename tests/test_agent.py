"""에이전트 그래프 테스트 (더미 모델).

실제 모델 대신 정해 둔 응답을 차례로 돌려주는 ScriptedModel을 build_agent(model=...)에 넣어
그래프 배선만 검증한다. API를 호출하지 않으며 결과가 항상 같다.

- 분기: 응답에 tool_calls가 있으면 tools 노드를 거쳐 모델로 돌아오고, 없으면 END로 끝난다.
- 도구 실행: tools 노드는 실제 도구 함수를 실행한다(conftest의 임시 데이터 사용).
- 모델 입력: 매 호출의 첫 메시지는 SYSTEM_PROMPT이고, 도구 결과는 ToolMessage로 다시 전달된다.
- 반복 상한: 모델이 도구 호출을 멈추지 않으면 recursion_limit에서 GraphRecursionError가 난다.

실행 방법: uv run pytest tests/test_agent.py
"""

import itertools
import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from pydantic import Field

from agent import SYSTEM_PROMPT, build_agent

RECURSION_LIMIT = 12  # main.py와 같은 값


class ScriptedModel(GenericFakeChatModel):
    """정해 둔 AIMessage를 차례로 돌려주고, 받은 입력과 바인딩된 도구를 기록한다."""

    inputs: list = Field(default_factory=list)
    bound_tool_names: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_names = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.inputs.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def tool_call(name, call_id="call-1", **args):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def calling(*calls):
    return AIMessage(content="", tool_calls=list(calls))


def run(model, request="요청"):
    graph = build_agent(model)
    result = graph.invoke(
        {"messages": [HumanMessage(content=request)]},
        config={"recursion_limit": RECURSION_LIMIT},
    )
    return result["messages"]


def kinds(messages):
    return [type(m).__name__ for m in messages]


def tool_result(message):
    assert isinstance(message, ToolMessage)
    return json.loads(message.text)


# ---------------------------------------------------------------------------
# 도구 바인딩과 모델 입력
# ---------------------------------------------------------------------------


class TestModelSetup:
    def test_domain_tools_are_bound_to_model(self):
        """세 도메인 함수가 Tool로 등록되어 모델에 바인딩된다."""
        model = ScriptedModel(messages=iter([AIMessage(content="답변")]))

        build_agent(model)

        assert model.bound_tool_names == ["list_issues", "create_issue", "update_issue_status"]

    def test_system_prompt_is_first_model_input(self):
        """모델 입력의 첫 메시지는 SYSTEM_PROMPT이고 그 뒤에 사용자 요청이 온다."""
        model = ScriptedModel(messages=iter([AIMessage(content="답변")]))

        run(model, "ISSUE-001 상태 알려줘")

        first_input = model.inputs[0]
        assert isinstance(first_input[0], SystemMessage)
        assert first_input[0].content == SYSTEM_PROMPT
        assert isinstance(first_input[1], HumanMessage)
        assert first_input[1].content == "ISSUE-001 상태 알려줘"

    def test_system_prompt_is_not_stored_in_state(self):
        """시스템 프롬프트는 호출 때만 붙이고 그래프 상태에는 남기지 않는다."""
        model = ScriptedModel(messages=iter([AIMessage(content="답변")]))

        messages = run(model)

        assert not any(isinstance(m, SystemMessage) for m in messages)


# ---------------------------------------------------------------------------
# 분기와 루프
# ---------------------------------------------------------------------------


class TestRouting:
    def test_answer_without_tool_calls_ends_immediately(self, saved_data):
        """tool_calls가 없으면 도구를 거치지 않고 바로 END로 끝난다."""
        before = saved_data()
        model = ScriptedModel(messages=iter([AIMessage(content="어떤 이슈인가요?")]))

        messages = run(model)

        assert kinds(messages) == ["HumanMessage", "AIMessage"]
        assert messages[-1].content == "어떤 이슈인가요?"
        assert len(model.inputs) == 1
        assert saved_data() == before

    def test_tool_call_runs_tool_then_returns_to_model(self, issue_status):
        """D-N4 경로: 도구 호출 → 도구 실행 → 모델 재호출 → 최종 답변으로 끝난다."""
        model = ScriptedModel(messages=iter([
            calling(tool_call("update_issue_status", issue_id="ISSUE-001", new_status="IN_PROGRESS")),
            AIMessage(content="ISSUE-001을 IN_PROGRESS로 변경했습니다."),
        ]))

        messages = run(model)

        assert kinds(messages) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
        assert messages[2].tool_call_id == "call-1"
        assert tool_result(messages[2])["ok"] is True
        assert issue_status("ISSUE-001") == "IN_PROGRESS"
        assert not messages[-1].tool_calls
        assert len(model.inputs) == 2

    def test_tool_result_is_passed_back_to_model(self):
        """D-N1 경로: 두 번째 모델 입력에 도구 결과(ToolMessage)가 들어 있다."""
        model = ScriptedModel(messages=iter([
            calling(tool_call("list_issues", project_id="PROJ-001")),
            AIMessage(content="이슈 3건입니다."),
        ]))

        run(model)

        second_input = model.inputs[1]
        assert isinstance(second_input[0], SystemMessage)
        result = tool_result(second_input[-1])
        assert [issue["id"] for issue in result["data"]["issues"]] == [
            "ISSUE-001", "ISSUE-002", "ISSUE-003",
        ]

    def test_failed_tool_result_returns_to_model(self, saved_data):
        """D-E3 경로: 도구가 실패해도 결과가 모델로 돌아가고, 데이터는 그대로다."""
        before = saved_data()
        model = ScriptedModel(messages=iter([
            calling(tool_call("update_issue_status", issue_id="ISSUE-001", new_status="DONE")),
            AIMessage(content="TODO에서 DONE으로 바로 변경할 수 없습니다."),
        ]))

        messages = run(model)

        assert kinds(messages) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
        result = tool_result(messages[2])
        assert result["ok"] is False
        assert result["error"]["code"] == "INVALID_TRANSITION"
        assert isinstance(model.inputs[1][-1], ToolMessage)
        assert saved_data() == before

    def test_multiple_tool_calls_in_one_response_all_run(self, issue_status):
        """한 응답의 여러 tool_calls는 모두 실행되고 각각 ToolMessage가 된다."""
        model = ScriptedModel(messages=iter([
            calling(
                tool_call("update_issue_status", "call-1", issue_id="ISSUE-001", new_status="IN_PROGRESS"),
                tool_call("update_issue_status", "call-2", issue_id="ISSUE-002", new_status="DONE"),
            ),
            AIMessage(content="두 이슈를 변경했습니다."),
        ]))

        messages = run(model)

        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        assert sorted(m.tool_call_id for m in tool_messages) == ["call-1", "call-2"]
        assert issue_status("ISSUE-001") == "IN_PROGRESS"
        assert issue_status("ISSUE-002") == "DONE"

    def test_sequential_tool_calls_loop_until_final_answer(self, saved_data):
        """도구 호출이 여러 번 이어져도 모델 ↔ 도구를 반복하다 최종 답변에서 끝난다."""
        model = ScriptedModel(messages=iter([
            calling(tool_call("list_issues", "call-1", project_id="PROJ-001", status="TODO")),
            calling(tool_call("create_issue", "call-2", project_id="PROJ-001",
                              title="오류 메시지 수정", priority="HIGH")),
            AIMessage(content="등록했습니다."),
        ]))

        messages = run(model)

        assert kinds(messages) == [
            "HumanMessage",
            "AIMessage", "ToolMessage",
            "AIMessage", "ToolMessage",
            "AIMessage",
        ]
        assert len(model.inputs) == 3
        assert len(saved_data()["issues"]) == 4

    def test_endless_tool_calls_stop_at_recursion_limit(self):
        """모델이 도구 호출을 멈추지 않으면 recursion_limit에서 GraphRecursionError가 난다."""
        endless = (
            calling(tool_call("list_issues", f"call-{n}", project_id="PROJ-001"))
            for n in itertools.count()
        )
        model = ScriptedModel(messages=endless)

        with pytest.raises(GraphRecursionError):
            run(model)
