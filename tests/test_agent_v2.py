"""V2 에이전트 그래프 테스트 (더미 모델). API를 호출하지 않는다.

Q4: 도구 바인딩, 모델 ↔ 도구 반복, 문서를 검색했을 때만 초안 검증으로 가는 분기를 확인한다.
초안 검증(check_answer)은 Q5에서 구현하므로 여기서는 항상 통과하는 가짜로 바꾼다.
"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

import agent_v2
from test_agent import ScriptedModel, calling, kinds, tool_call

SEARCH_RESULT = {
    "status": "found",
    "evidence": [{"text": "관리자에게 문의", "source": "login_requirements.pdf", "page": 1}],
    "rewrites": 0,
}


class UnboundModel:
    """도구를 바인딩해야 쓸 수 있는 모델. 바인딩된 모델은 정해 둔 응답을 차례로 돌려준다."""

    def __init__(self, *responses):
        self.bound = ScriptedModel(messages=iter(responses))
        self.bind_options = None

    def bind_tools(self, tools, **options):
        self.bind_options = options
        return self.bound.bind_tools(tools)

    def invoke(self, *args, **kwargs):
        raise AssertionError("도구를 바인딩하지 않은 모델을 호출했습니다.")


@pytest.fixture
def searches():
    """search_documents가 받은 검색어."""
    return []


@pytest.fixture
def document_tool(searches):
    @tool
    def search_documents(query: str) -> str:
        """문서를 검색한다."""
        searches.append(query)
        return json.dumps(SEARCH_RESULT, ensure_ascii=False)

    return search_documents


@pytest.fixture
def validated_drafts(monkeypatch):
    """검증 단계에 도착한 초안."""
    drafts = []

    def check_answer(state, reviewer):
        drafts.append(state["draft"])
        return {"supported": True, "feedback": ""}

    monkeypatch.setattr(agent_v2, "check_answer", check_answer)
    return drafts


@pytest.fixture
def run(document_tool, validated_drafts):
    def _run(model, question="요청"):
        graph = agent_v2.build_workflow(model, None, document_tool)
        return graph.invoke({"question": question, "messages": [HumanMessage(content=question)]},
                            config={"recursion_limit": 20})

    return _run


def search_call(call_id="search-1", query="잠긴 계정 문구"):
    return tool_call("search_documents", call_id, query=query)


# --- Q4: 도구 바인딩과 모델 입력 ---


def test_domain_tools_and_document_search_are_bound(document_tool):
    model = UnboundModel()

    agent_v2.build_workflow(model, None, document_tool)

    assert sorted(model.bound.bound_tool_names) == [
        "create_issue", "list_issues", "search_documents", "update_issue_status",
    ]


def test_parallel_tool_calls_are_turned_off(document_tool):
    model = UnboundModel()

    agent_v2.build_workflow(model, None, document_tool)

    assert model.bind_options == {"parallel_tool_calls": False}


def test_model_receives_the_system_prompt_before_the_question(run):
    model = UnboundModel(AIMessage(content="답변"))

    result = run(model, "ISSUE-001 상태 알려줘")

    [system, question] = model.bound.inputs[0]
    assert isinstance(system, SystemMessage) and system.content == agent_v2.PROMPT
    assert isinstance(question, HumanMessage) and question.content == "ISSUE-001 상태 알려줘"
    assert not any(isinstance(m, SystemMessage) for m in result["messages"])


# --- Q4: 분기 ---


def test_answer_without_tools_finishes_without_validation(run, validated_drafts):
    result = run(UnboundModel(AIMessage(content="어떤 이슈인가요?")))

    assert result["answer"] == "어떤 이슈인가요?"
    assert validated_drafts == []


def test_domain_tool_only_request_finishes_without_validation(run, validated_drafts, searches, saved_data):
    before = saved_data()
    model = UnboundModel(calling(tool_call("list_issues", project_id="PROJ-001")),
                         AIMessage(content="이슈 3건입니다."))

    result = run(model)

    assert kinds(result["messages"]) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert result["answer"] == "이슈 3건입니다."
    assert searches == []
    assert validated_drafts == []
    assert saved_data() == before


def test_failed_domain_tool_result_returns_to_the_model_without_validation(run, validated_drafts, saved_data):
    before = saved_data()
    model = UnboundModel(
        calling(tool_call("update_issue_status", issue_id="ISSUE-001", new_status="DONE")),
        AIMessage(content="TODO에서 DONE으로 바로 변경할 수 없습니다."),
    )

    result = run(model)

    returned = model.bound.inputs[1][-1]
    assert isinstance(returned, ToolMessage)
    assert json.loads(returned.text)["error"]["code"] == "INVALID_TRANSITION"
    assert result["answer"] == "TODO에서 DONE으로 바로 변경할 수 없습니다."
    assert validated_drafts == []
    assert saved_data() == before


def test_tool_result_is_passed_back_to_the_model(run):
    model = UnboundModel(calling(search_call()), AIMessage(content="초안"))

    run(model)

    assert len(model.bound.inputs) == 2
    second_input = model.bound.inputs[1]
    assert kinds(second_input) == ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage"]
    assert json.loads(second_input[-1].text) == SEARCH_RESULT


def test_document_answer_goes_to_validation_as_a_draft(run, validated_drafts, searches):
    result = run(UnboundModel(calling(search_call(query="잠긴 계정")), AIMessage(content="초안")))

    assert searches == ["잠긴 계정"]
    assert result["draft"] == "초안"
    assert result["revisions"] == 0
    assert validated_drafts == ["초안"]


@pytest.mark.parametrize("order", [("search", "list"), ("list", "search")])
def test_answer_using_both_tools_is_validated_whichever_ran_last(run, validated_drafts, order):
    calls = {"search": search_call(), "list": tool_call("list_issues", "list-1", project_id="PROJ-001")}
    model = UnboundModel(*(calling(calls[name]) for name in order), AIMessage(content="종합 답변"))

    result = run(model)

    assert [m.name for m in result["messages"] if isinstance(m, ToolMessage)] == [
        calls[name]["name"] for name in order
    ]
    assert validated_drafts == ["종합 답변"]


def test_change_request_is_saved_once_without_validation(run, validated_drafts, saved_data):
    model = UnboundModel(
        calling(tool_call("create_issue", project_id="PROJ-001", title="오류 메시지 수정", priority="HIGH")),
        AIMessage(content="ISSUE-004를 등록했습니다."),
    )

    result = run(model)

    assert result["answer"] == "ISSUE-004를 등록했습니다."
    assert [i["id"] for i in saved_data()["issues"]] == ["ISSUE-001", "ISSUE-002", "ISSUE-003", "ISSUE-004"]
    assert validated_drafts == []


def test_answer_question_returns_the_answer_and_tool_results(document_tool, validated_drafts):
    model = UnboundModel(calling(tool_call("list_issues", project_id="PROJ-001", status="DONE")),
                         AIMessage(content="ISSUE-003입니다."))
    graph = agent_v2.build_workflow(model, None, document_tool)

    answer, results = agent_v2.answer_question("완료된 이슈는?", graph, model, None)

    assert answer == "ISSUE-003입니다."
    assert [r["tool"] for r in results] == ["list_issues"]
    assert [i["id"] for i in json.loads(results[0]["content"])["data"]["issues"]] == ["ISSUE-003"]
