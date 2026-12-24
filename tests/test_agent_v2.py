"""V2 에이전트 그래프 테스트 (더미 모델). API를 호출하지 않는다.

Q4: 도구 바인딩, 모델 ↔ 도구 반복, 문서를 검색했을 때만 초안 검증으로 가는 분기를 확인한다.
Q4 테스트에서는 초안 검증(check_answer)을 항상 통과하는 가짜로 바꾼다.

Q5: 답변의 출처와 내용을 검사하고, 도구를 다시 부르지 않고 한 번만 수정하는지 확인한다.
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
    """도구를 바인딩하기 전의 모델. 바인딩된 모델은 정해 둔 응답을 차례로 돌려준다.

    바인딩하지 않고 직접 호출하면 revisions를 차례로 돌려준다(Q5의 답안 수정). 없으면 실패한다.
    """

    def __init__(self, *responses, revisions=()):
        self.bound = ScriptedModel(messages=iter(responses))
        self.bind_options = None
        self.revisions = list(revisions)
        self.revision_inputs = []

    def bind_tools(self, tools, **options):
        self.bind_options = options
        return self.bound.bind_tools(tools)

    def invoke(self, messages, *args, **kwargs):
        assert self.revisions, "도구를 바인딩하지 않은 모델을 호출했습니다."
        self.revision_inputs.append(messages)
        return AIMessage(content=self.revisions.pop(0))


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


# --- Q5: check_answer ---

CITED = "관리자에게 문의하라고 표시합니다. [login_requirements.pdf p.1]"
WRONG_PAGE = "관리자에게 문의하라고 표시합니다. [login_requirements.pdf p.9]"
NOT_FOUND = {"status": "insufficient", "evidence": [], "rewrites": 1}


class FakeReviewer:
    """정해 둔 판정을 차례로 돌려주고, 마지막 판정은 계속 되풀이한다."""

    def __init__(self, *verdicts):
        self.verdicts = [{"supported": ok, "feedback": feedback} for ok, feedback in verdicts]
        self.inputs = []

    def invoke(self, messages):
        self.inputs.append(messages)
        return self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]


def text_of(messages):
    return "\n".join(m.text for m in messages)


def answer_state(draft, search_result=SEARCH_RESULT):
    return {
        "question": "잠긴 계정 문구는?",
        "draft": draft,
        "revisions": 0,
        "messages": [
            HumanMessage(content="잠긴 계정 문구는?"),
            calling(search_call()),
            ToolMessage(content=json.dumps(search_result, ensure_ascii=False),
                        name="search_documents", tool_call_id="search-1"),
            AIMessage(content=draft),
        ],
    }


def test_answer_with_found_source_and_supported_content_passes():
    assert agent_v2.check_answer(answer_state(CITED), FakeReviewer((True, "")))["supported"] is True


def test_answer_the_reviewer_rejects_fails_with_its_feedback():
    checked = agent_v2.check_answer(answer_state(CITED), FakeReviewer((False, "해제 시간은 문서에 없습니다.")))

    assert checked["supported"] is False
    assert "해제 시간은 문서에 없습니다." in checked["feedback"]


@pytest.mark.parametrize("wrong", ["[login_requirements.pdf p.9]", "[other.pdf p.1]"])
def test_source_that_was_not_found_fails_even_if_the_reviewer_approves(wrong):
    # 올바른 출처가 함께 있어도 잘못된 출처가 하나라도 있으면 불합격이다.
    checked = agent_v2.check_answer(answer_state(f"{CITED}{wrong}"), FakeReviewer((True, "")))

    assert checked["supported"] is False
    assert wrong in checked["feedback"]


def test_document_answer_without_a_source_fails():
    checked = agent_v2.check_answer(answer_state("관리자에게 문의하라고 표시합니다."), FakeReviewer((True, "")))

    assert checked["supported"] is False
    assert checked["feedback"]


def test_unknown_answer_needs_no_source_when_nothing_was_found():
    # V2-06, V2-07: 문서에 근거가 없으면 출처 없이 "확인 불가"라고 답할 수 있다.
    checked = agent_v2.check_answer(answer_state("문서에서 확인할 수 없습니다.", NOT_FOUND), FakeReviewer((True, "")))

    assert checked["supported"] is True


def test_source_fails_when_nothing_was_found():
    checked = agent_v2.check_answer(answer_state(CITED, NOT_FOUND), FakeReviewer((True, "")))

    assert checked["supported"] is False
    assert "[login_requirements.pdf p.1]" in checked["feedback"]


def test_guess_the_reviewer_rejects_fails_when_nothing_was_found():
    checked = agent_v2.check_answer(answer_state("프로덕션 IP는 1.2.3.4입니다.", NOT_FOUND),
                                    FakeReviewer((False, "문서에 없는 정보입니다.")))

    assert checked["supported"] is False
    assert "문서에 없는 정보입니다." in checked["feedback"]


def test_feedback_keeps_both_the_wrong_source_and_the_reviewer_reason():
    # 수정 기회는 한 번뿐이므로 고칠 점을 모두 전달해야 한다.
    checked = agent_v2.check_answer(answer_state(WRONG_PAGE), FakeReviewer((False, "해제 시간은 문서에 없습니다.")))

    assert checked["supported"] is False
    assert "[login_requirements.pdf p.9]" in checked["feedback"]
    assert "해제 시간은 문서에 없습니다." in checked["feedback"]


def test_reviewer_sees_the_question_the_draft_and_every_tool_result():
    # 근거 문구가 도구 결과에서 왔는지 알 수 있도록 초안에는 넣지 않는다.
    draft = "검토할 초안입니다. [login_requirements.pdf p.1]"
    state = answer_state(draft)
    state["messages"][1:1] = [
        calling(tool_call("list_issues", "list-1", project_id="PROJ-001")),
        ToolMessage(content='{"ok": true, "data": "업무 도구 결과"}', name="list_issues", tool_call_id="list-1"),
    ]
    reviewer = FakeReviewer((True, ""))

    agent_v2.check_answer(state, reviewer)

    seen = text_of(reviewer.inputs[0])
    for expected in ("잠긴 계정 문구는?", draft, "관리자에게 문의", "업무 도구 결과"):
        assert expected in seen


# --- Q5: route_review ---


@pytest.mark.parametrize("supported, revisions, expected", [
    (True, 0, "finish"), (True, 1, "finish"), (False, 0, "revise"), (False, 1, "unverified"),
])
def test_review_allows_only_one_revision(supported, revisions, expected):
    assert agent_v2.route_review({"supported": supported, "revisions": revisions}) == expected


# --- Q5: 검증과 수정 흐름 ---


def run_reviewed(model, reviewer, document_tool):
    graph = agent_v2.build_workflow(model, reviewer, document_tool)
    return graph.invoke({"question": "잠긴 계정 문구는?", "messages": [HumanMessage(content="잠긴 계정 문구는?")]},
                        config={"recursion_limit": 20})


def test_supported_draft_becomes_the_answer_without_revision(document_tool):
    model = UnboundModel(calling(search_call()), AIMessage(content=CITED))

    result = run_reviewed(model, FakeReviewer((True, "")), document_tool)

    assert result["answer"] == CITED
    assert model.revision_inputs == []


def test_wrong_page_is_revised_once_without_searching_again(document_tool, searches):
    model = UnboundModel(calling(search_call()), AIMessage(content=WRONG_PAGE), revisions=[CITED])

    result = run_reviewed(model, FakeReviewer((True, "")), document_tool)

    assert result["answer"] == CITED
    assert result["revisions"] == 1
    assert len(searches) == 1
    assert len(model.bound.inputs) == 2  # 도구가 연결된 모델은 도구 요청과 초안 작성에만 쓴다.


def test_revision_is_based_on_the_draft_feedback_and_existing_tool_results(document_tool):
    # 근거 문구가 도구 결과에서 왔는지 알 수 있도록 초안에는 넣지 않는다.
    draft = "해제에는 10분이 걸립니다. [login_requirements.pdf p.1]"
    model = UnboundModel(calling(search_call()), AIMessage(content=draft), revisions=[CITED])

    run_reviewed(model, FakeReviewer((False, "해제 시간은 근거가 없습니다."), (True, "")), document_tool)

    [revision_input] = model.revision_inputs
    seen = text_of(revision_input)
    for expected in ("잠긴 계정 문구는?", "해제에는 10분이 걸립니다.", "해제 시간은 근거가 없습니다.",
                     "관리자에게 문의"):
        assert expected in seen


def test_second_failure_ends_as_unverified(document_tool, searches):
    model = UnboundModel(calling(search_call()), AIMessage(content=WRONG_PAGE), revisions=[WRONG_PAGE, CITED])

    result = run_reviewed(model, FakeReviewer((True, "")), document_tool)

    assert "검증하지 못했습니다" in result["answer"]
    assert WRONG_PAGE not in result["answer"]
    assert len(model.revision_inputs) == 1
    assert len(searches) == 1


def test_revision_does_not_repeat_a_saved_change(document_tool, saved_data):
    model = UnboundModel(
        calling(tool_call("create_issue", project_id="PROJ-001", title="잠긴 계정 테스트", priority="HIGH")),
        calling(search_call()),
        AIMessage(content=WRONG_PAGE),
        revisions=[CITED],
    )

    result = run_reviewed(model, FakeReviewer((True, "")), document_tool)

    assert result["answer"] == CITED
    assert len(saved_data()["issues"]) == 4
