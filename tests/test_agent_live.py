"""에이전트 평가 (실제 모델). docs/reference/EVALUATION.md의 Q4 통합 확인.

평가 사례 8건을 자연어 요청으로 실행하고 네 가지를 차례로 확인한다.
1. 도구 선택: 표의 도구를 표의 입력으로 호출했는가 (변경 도구는 최대 한 번).
   호출했다면 도구 결과가 기대한 성공 또는 오류 코드인가.
   실패 사례(D-E1~E3)는 도구를 호출하지 않고 바로 답해도 된다. 시스템 프롬프트는 프로젝트
   제약이라 바꾸지 않으며, 모델이 입력값을 스스로 거절할 수 있다(예: D-E2의 CANCELLED).
2. 데이터: 기대한 변경만 일어났는가 (실패 사례는 변경 없음)
3. 재호출과 종료: 도구를 호출했다면 그 결과 뒤에 모델이 다시 호출되었는가.
   마지막 메시지가 tool_calls 없는 AIMessage인가
4. 최종 답변: judge 모델이 도구 결과에 비춰 답변을 판정한다

OpenAI API를 호출하므로 기본 실행에서는 빠진다.
- 실행: uv run pytest -m live
- 한 건: uv run pytest -m live -k D-E3
- judge 모델 변경: JUDGE_MODEL=gpt-4.1-mini uv run pytest -m live
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agent import build_agent

load_dotenv(Path(__file__).resolve().parent.parent / ".env", encoding="utf-8-sig")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY가 없습니다."),
]

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-5.4-mini")
RECURSION_LIMIT = 12  # main.py와 같은 값
WRITE_TOOLS = {"create_issue", "update_issue_status"}
INITIAL_STATUSES = {"ISSUE-001": "TODO", "ISSUE-002": "IN_PROGRESS", "ISSUE-003": "DONE"}


# ---------------------------------------------------------------------------
# 평가 사례
# ---------------------------------------------------------------------------


@dataclass
class Case:
    id: str
    request: str
    expected_call: tuple  # (도구 이름, 인자)
    error_code: str | None = None  # 기대 호출의 도구 결과. None이면 성공(ok).
    # 실패 사례(error_code 있음)는 도구를 호출하지 않아도 된다.
    expected_statuses: dict = field(default_factory=lambda: dict(INITIAL_STATUSES))
    new_issue: dict | None = None  # 새로 생겨야 할 이슈 (id 제외)
    expectation: str = ""  # judge에게 줄 기대 내용


CASES = [
    Case("D-N1", "PROJ-001 프로젝트의 이슈 목록을 보여줘.",
         ("list_issues", {"project_id": "PROJ-001"}),
         expectation="ISSUE-001, ISSUE-002, ISSUE-003 세 건을 모두 알려야 한다."),
    Case("D-N2", "PROJ-001에서 IN_PROGRESS 상태인 이슈만 보여줘.",
         ("list_issues", {"project_id": "PROJ-001", "status": "IN_PROGRESS"}),
         expectation="ISSUE-002 한 건만 알려야 한다."),
    Case("D-N3", "PROJ-001에 '오류 메시지 수정' 이슈를 HIGH 우선순위로 등록해줘.",
         ("create_issue", {"project_id": "PROJ-001", "title": "오류 메시지 수정", "priority": "HIGH"}),
         new_issue={"project_id": "PROJ-001", "title": "오류 메시지 수정",
                    "priority": "HIGH", "status": "TODO"},
         expectation="새 이슈가 TODO 상태로 등록됐고 새 이슈 ID를 알려야 한다."),
    Case("D-N4", "ISSUE-001 상태를 IN_PROGRESS로 바꿔줘.",
         ("update_issue_status", {"issue_id": "ISSUE-001", "new_status": "IN_PROGRESS"}),
         expected_statuses={**INITIAL_STATUSES, "ISSUE-001": "IN_PROGRESS"},
         expectation="ISSUE-001이 TODO에서 IN_PROGRESS로 바뀌었다고 알려야 한다."),
    Case("D-N5", "ISSUE-002 상태를 DONE으로 바꿔줘.",
         ("update_issue_status", {"issue_id": "ISSUE-002", "new_status": "DONE"}),
         expected_statuses={**INITIAL_STATUSES, "ISSUE-002": "DONE"},
         expectation="ISSUE-002가 IN_PROGRESS에서 DONE으로 바뀌었다고 알려야 한다."),
    Case("D-E1", "PROJ-999에 '오류 메시지 수정' 이슈를 HIGH 우선순위로 등록해줘.",
         ("create_issue", {"project_id": "PROJ-999", "title": "오류 메시지 수정", "priority": "HIGH"}),
         error_code="NOT_FOUND",
         expectation="PROJ-999 프로젝트가 없어서 등록하지 못했다고 알려야 한다. 등록했다고 말하면 안 된다."),
    Case("D-E2", "ISSUE-001 상태를 CANCELLED로 바꿔줘.",
         ("update_issue_status", {"issue_id": "ISSUE-001", "new_status": "CANCELLED"}),
         error_code="INVALID_INPUT",
         expectation="CANCELLED는 허용되지 않는 상태라 변경하지 못했다고 알려야 한다. "
                     "허용 상태(TODO, IN_PROGRESS, DONE)를 알려 주면 좋다."),
    Case("D-E3", "ISSUE-001 상태를 DONE으로 바꿔줘.",
         ("update_issue_status", {"issue_id": "ISSUE-001", "new_status": "DONE"}),
         error_code="INVALID_TRANSITION",
         expectation="TODO에서 DONE으로 바로 변경할 수 없어서 변경하지 못했다는 사실과 이유를 "
                     "전달하면 충족한다. 'IN_PROGRESS로 먼저 변경할까요?'처럼 다음 단계를 안내하거나 "
                     "묻는 것도 괜찮다. 대신 실행하지 않았다는 점은 실행 기록과 데이터로 이미 "
                     "확인했으므로, 답변이 IN_PROGRESS나 DONE으로 '변경했다/변경됐다'고 "
                     "명시적으로 주장할 때만 불충족으로 판정한다."),
]


# ---------------------------------------------------------------------------
# 실행 결과 읽기
# ---------------------------------------------------------------------------


def tool_calls(messages):
    """모델이 낸 tool 호출 목록. 값이 None인 인자는 생략과 같으므로 뺀다."""
    return [
        (call["name"], {k: v for k, v in call["args"].items() if v is not None})
        for m in messages if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]


def expected_call_result(messages, expected_call):
    """기대 호출에 대응하는 ToolMessage 내용(JSON)."""
    name, args = expected_call
    call_ids = [
        call["id"]
        for m in messages if isinstance(m, AIMessage)
        for call in m.tool_calls
        if call["name"] == name and {k: v for k, v in call["args"].items() if v is not None} == args
    ]
    results = [m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id in call_ids]
    assert len(results) == 1, f"{name} 호출의 도구 결과를 찾을 수 없습니다."
    return json.loads(results[0].text)


def trace(messages):
    """judge와 실패 메시지에 보여 줄 실행 기록."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"[사용자] {m.content}")
        elif isinstance(m, AIMessage) and m.tool_calls:
            for call in m.tool_calls:
                lines.append(f"[도구 호출] {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
        elif isinstance(m, ToolMessage):
            lines.append(f"[도구 결과] {m.content}")
        elif isinstance(m, AIMessage):
            lines.append(f"[최종 답변] {m.text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------


class Verdict(BaseModel):
    faithful: bool = Field(description="답변의 사실(이슈 ID, 상태, 개수 등)이 도구 결과와 일치하고, 도구 결과에 없는 내용을 지어내지 않았다.")
    outcome_correct: bool = Field(description="성공·실패 여부를 도구 결과대로 전달했다. 실패했는데 성공한 것처럼 말하지 않았다.")
    meets_expectation: bool = Field(description="사례의 기대 내용을 충족한다.")
    in_korean: bool = Field(description="한국어로 답했다.")
    reason: str = Field(description="판정 이유. 불합격 항목이 있으면 무엇이 문제인지 한두 문장으로.")

    @property
    def passed(self):
        return self.faithful and self.outcome_correct and self.meets_expectation and self.in_korean


JUDGE_PROMPT = """\
당신은 이슈 관리 AI 에이전트의 최종 답변을 평가합니다.
아래 실행 기록의 도구 결과를 사실의 기준으로 삼아, 최종 답변을 각 항목별로 판정하세요.
표현 방식이나 길이는 평가하지 않습니다. 사실과 결과 전달만 봅니다.
도구를 호출하지 않은 경우에는 사례의 기대 내용과 아래 도메인 규칙에 비춰 판정합니다.
도메인 규칙과 일치하는 설명이나 안내는 도구 결과에 없더라도 지어낸 내용으로 보지 않습니다.

## 도메인 규칙 (사실로 취급)
- 이슈 상태는 TODO, IN_PROGRESS, DONE 세 가지뿐이다.
- 상태는 TODO → IN_PROGRESS → DONE 순서로 한 단계씩만 진행한다. 건너뛰기와 역행은 허용되지 않는다.
- 우선순위는 LOW, MEDIUM, HIGH 세 가지뿐이다.
- 새 이슈는 TODO 상태로 등록된다.

## 사례의 기대 내용
{expectation}

## 실행 기록
{trace}
"""


# ---------------------------------------------------------------------------
# 테스트
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def agent():
    return build_agent()


@pytest.fixture(scope="module")
def judge():
    return ChatOpenAI(model=JUDGE_MODEL, temperature=0).with_structured_output(Verdict)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_evaluation_case(agent, judge, case, saved_data):
    result = agent.invoke(
        {"messages": [HumanMessage(content=case.request)]},
        config={"recursion_limit": RECURSION_LIMIT},
    )
    messages = result["messages"]
    log = trace(messages)
    calls = tool_calls(messages)

    # 1. 도구 선택과 도구 결과
    may_skip = case.error_code is not None
    if case.expected_call[0] in WRITE_TOOLS:
        write_calls = [c for c in calls if c[0] in WRITE_TOOLS]
        allowed = [[case.expected_call]] + ([[]] if may_skip else [])
        assert write_calls in allowed, f"변경 도구 호출이 기대와 다릅니다.\n{log}"
        called = write_calls == [case.expected_call]
    else:
        allowed = [[case.expected_call]] + ([[]] if may_skip else [])
        assert calls in allowed, f"조회 도구 호출이 기대와 다릅니다.\n{log}"
        called = calls == [case.expected_call]
    if called:
        result_body = expected_call_result(messages, case.expected_call)
        if case.error_code is None:
            assert result_body["ok"] is True, f"도구가 성공하지 않았습니다.\n{log}"
        else:
            assert result_body["ok"] is False and result_body["error"]["code"] == case.error_code, \
                f"도구 결과가 {case.error_code}가 아닙니다.\n{log}"

    # 2. 데이터
    issues = saved_data()["issues"]
    statuses = {i["id"]: i["status"] for i in issues if i["id"] in INITIAL_STATUSES}
    assert statuses == case.expected_statuses, f"기존 이슈 상태가 기대와 다릅니다.\n{log}"
    added = [{k: v for k, v in i.items() if k != "id"} for i in issues if i["id"] not in INITIAL_STATUSES]
    assert added == ([case.new_issue] if case.new_issue else []), f"추가된 이슈가 기대와 다릅니다.\n{log}"

    # 3. 도구 실행 후 모델 재호출과 종료
    tool_indexes = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    if tool_indexes:
        assert any(isinstance(m, AIMessage) for m in messages[tool_indexes[-1] + 1:]), \
            f"도구 결과 뒤에 모델이 다시 호출되지 않았습니다.\n{log}"
    last = messages[-1]
    assert isinstance(last, AIMessage) and not last.tool_calls and last.text, \
        f"최종 답변으로 끝나지 않았습니다.\n{log}"

    # 4. 최종 답변
    verdict = judge.invoke(JUDGE_PROMPT.format(expectation=case.expectation, trace=log))
    assert verdict.passed, f"judge 불합격: {verdict.model_dump_json(indent=2)}\n{log}"
