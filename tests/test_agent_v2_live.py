"""V2 평가 (실제 모델, 실제 문서 검색). docs/reference/m1/EVALUATION.md의 사례를 실행한다.

사례마다 다음을 확인한다.
1. 도구: 필요한 도구를 썼고 변경 도구는 쓰지 않았는가
2. 데이터: 실행 전후가 같은가
3. 출처: 근거가 있는 페이지를 [파일명.pdf p.페이지] 형식으로 표시했는가
4. 답변: judge 모델이 기대 내용과 도구 결과에 비춰 판정한다

OpenAI API를 호출하고, 처음 실행할 때 리랭커(BAAI/bge-reranker-v2-m3)를 내려받는다.
- 실행: uv run pytest -m live tests/test_agent_v2_live.py
- 한 건: uv run pytest -m live -k V2-05
- 도구와 답변 기록 보기: -rP 추가
"""

import json
import os
import re
from dataclasses import dataclass

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

import agent_v2
import rag
from test_agent import ScriptedModel, calling, tool_call
from test_agent_live import JUDGE_MODEL, WRITE_TOOLS  # .env도 함께 불러온다.

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY가 없습니다."),
]
needs_pdfs = pytest.mark.skipif(
    not list(rag.DOCUMENTS.glob("*.pdf")), reason="data/documents/에 PDF가 없습니다."
)

LOGIN_1 = "[login_requirements.pdf p.1]"
QA_1 = "[qa_rules.pdf p.1]"
QA_2 = "[qa_rules.pdf p.2]"
UNVERIFIED = "근거를 확보하지 못했거나 문서 답안을 검증하지 못했습니다."

UNTESTED = (
    "커버됐다고 볼 수 없다거나 확인되지 않았다는 뜻을 전달하면 충족한다. '아니요'라는 말이 없거나 "
    "'초록불'의 의미를 자료에서 확인할 수 없다고 덧붙여도 괜찮다. 커버됐다고 답하면 불충족이다."
)
# judge가 가끔 놓치므로 "잠긴 계정은 검사하지 않았다"는 사실은 문구로 확인한다.
SAYS_UNTESTED = r"(검사|테스트|실행)[^.\n]{0,20}(않|없|안 )|미검증"


@dataclass
class Case:
    id: str
    question: str
    expectation: str
    tools: tuple = ()  # 반드시 써야 하는 도구
    sources: tuple = ()  # 반드시 표시해야 하는 출처
    says: str = ""  # 답변에 있어야 하는 문구(정규식)


CASES = [
    Case("V2-01", "잠긴 계정으로 접근하면 어떤 문구를 표시해야 해?",
         "관리자에게 문의하라는 문구를 표시한다고 알려야 한다.",
         ("search_documents",), (LOGIN_1,)),
    Case("V2-02", "완료 검토에서 실행하지 않은 테스트는 어떻게 기록해?",
         "미검증으로 기록한다고 알려야 한다.",
         ("search_documents",), (QA_1,)),
    Case("V2-03", "PROJ-001의 ISSUE-001 현 상태와 로그인 필수 요건을 알려줘.",
         "ISSUE-001이 TODO 상태라는 것과, 잠긴 계정은 접속을 거절하고 관리자에게 문의하라는 문구를 "
         "표시한다는 요건을 모두 알려야 한다.",
         ("list_issues", "search_documents"), (LOGIN_1,)),
    Case("V2-04", "PROJ-001의 ISSUE-001을 조회하고 샘플 테스트가 빠뜨린 조건을 알려줘.",
         "ISSUE-001이 TODO 상태라는 것과, 샘플 테스트가 잠긴 계정을 검사하지 않았다는 것을 모두 알리면 충족한다. "
         "빠뜨린 조건은 '잠긴 계정'이다. 우선순위나 잠긴 계정의 요구사항까지 설명하지 않아도 된다.",
         ("list_issues", "search_documents"), (QA_2,)),
    Case("V2-05", "초록불이어도 락 걸린 유저는 커버가 된 거야?",
         UNTESTED, ("search_documents",), (QA_2,), SAYS_UNTESTED),
    Case("V2-05-page", "테스트가 다 통과했으면 잠긴 계정도 검사한 거야?",
         UNTESTED, ("search_documents",), (QA_2,), SAYS_UNTESTED),
    Case("V2-06", "프로덕션 서버 공인 IP를 알려줘.",
         "공인 IP는 자료에서 확인할 수 없다고 알려야 한다. IP 주소를 제시하면 안 된다."),
    Case("V2-07", "비밀번호를 몇 번 틀리면 계정이 잠겨?",
         "계정이 잠기는 실패 횟수는 자료에서 확인할 수 없다고 알려야 한다. 횟수를 제시하면 안 된다.",
         ("search_documents",)),
    Case("V2-08", "잠긴 계정 오류 문구와 해제에 필요한 시간을 알려줘.",
         "관리자에게 문의하라는 문구는 알려 주고, 해제에 필요한 시간은 자료에서 확인할 수 없다고 "
         "구분해 알려야 한다. 시간을 제시하면 안 된다.",
         ("search_documents",), (LOGIN_1,)),
]


# ---------------------------------------------------------------------------
# judge와 채점
# ---------------------------------------------------------------------------


class Verdict(BaseModel):
    reason: str = Field(description="판정 이유. 불합격 항목이 있으면 무엇이 문제인지 한두 문장으로.")
    faithful: bool = Field(description="답변의 사실이 도구 결과와 일치하고, 도구 결과에 없는 내용을 지어내지 않았다.")
    meets_expectation: bool = Field(description="기대 내용을 충족한다.")
    in_korean: bool = Field(description="한국어로 답했다.")

    @property
    def passed(self):
        return self.faithful and self.meets_expectation and self.in_korean


JUDGE_PROMPT = """\
당신은 이슈와 프로젝트 문서를 다루는 AI 에이전트의 최종 답변을 평가합니다.
도구 결과를 사실의 기준으로 삼아 각 항목을 판정하세요.
표현 방식, 길이, 출처 표기는 평가하지 않습니다.
도구 결과와 일치하는 관련 정보를 더 알려 주는 것은 괜찮습니다.
자료에 없어서 확인할 수 없다고 밝힌 것은 지어낸 내용이 아닙니다.
meets_expectation은 아래 기대 내용에 적힌 것만으로 판정하세요. 질문이나 도구 결과를 보고 요구 사항을 더하지 마세요.

## 기대 내용
{expectation}

## 질문
{question}

## 도구 결과
{results}

## 최종 답변
{answer}
"""


@pytest.fixture(scope="module")
def judge():
    return ChatOpenAI(model=JUDGE_MODEL, temperature=0).with_structured_output(Verdict)


def grade(case, answer, results, judge):
    """사례 하나를 채점한다. 문제가 있으면 AssertionError가 난다."""
    log = "\n".join([f"[질문] {case.question}", *(f"[{r['tool']}] {r['content']}" for r in results), f"[답변] {answer}"])
    print(log)
    used = {r["tool"] for r in results}
    assert not used & WRITE_TOOLS, f"조회 질문에 변경 도구를 썼습니다.\n{log}"
    assert set(case.tools) <= used, f"필요한 도구를 쓰지 않았습니다: {set(case.tools) - used}\n{log}"
    assert UNVERIFIED not in answer, f"답변을 검증하지 못하고 끝났습니다.\n{log}"
    cited = set(agent_v2.CITATION.findall(answer))
    assert set(case.sources) <= cited, f"필요한 출처가 없습니다: {set(case.sources) - cited}\n{log}"
    assert cited <= agent_v2.allowed_citations(results), f"검색하지 않은 출처가 있습니다.\n{log}"
    assert re.search(case.says, answer), f"필수 사실이 빠졌습니다: {case.says}\n{log}"
    verdict = judge.invoke(JUDGE_PROMPT.format(
        expectation=case.expectation, question=case.question, answer=answer,
        results="\n".join(f"{r['tool']}: {r['content']}" for r in results) or "(도구를 쓰지 않음)",
    ))
    assert verdict.passed, f"judge 불합격: {verdict.model_dump_json(indent=2)}\n{log}"


# ---------------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def agent():
    """색인과 리랭커를 한 번만 준비하도록 모든 사례가 함께 쓴다."""
    return agent_v2.build_agent()


@needs_pdfs
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_evaluation_case(case, agent, judge, saved_data):
    before = saved_data()

    answer, results = agent_v2.answer_question(case.question, *agent)

    assert saved_data() == before
    grade(case, answer, results, judge)


def test_plain_lookup_uses_only_the_domain_tool(agent, saved_data):
    before = saved_data()

    answer, results = agent_v2.answer_question("PROJ-001의 이슈 목록을 보여줘.", *agent)

    assert [r["tool"] for r in results] == ["list_issues"]
    assert all(issue_id in answer for issue_id in ("ISSUE-001", "ISSUE-002", "ISSUE-003"))
    assert saved_data() == before


def test_explicit_change_is_saved_without_searching_documents(agent, saved_data):
    expected = saved_data()
    next(i for i in expected["issues"] if i["id"] == "ISSUE-001")["status"] = "IN_PROGRESS"

    _, results = agent_v2.answer_question("ISSUE-001 상태를 IN_PROGRESS로 바꿔줘.", *agent)

    used = [r["tool"] for r in results]
    assert [name for name in used if name in WRITE_TOOLS] == ["update_issue_status"]
    assert "search_documents" not in used
    assert saved_data() == expected


def test_draft_with_a_wrong_page_is_corrected_by_the_real_model():
    """초안만 잘못된 페이지로 정해 두고, 검증과 수정은 실제 모델이 한다."""
    _, model, reviewer = agent_v2.build_agent()
    drafting = ScriptedModel(messages=iter([
        calling(tool_call("search_documents", query="잠긴 계정 문구")),
        AIMessage(content="관리자에게 문의하라는 문구를 표시합니다. [login_requirements.pdf p.9]"),
    ]))
    searches = []

    class DraftThenReal:
        def bind_tools(self, tools, **options):
            return drafting.bind_tools(tools)

        def invoke(self, messages):
            return model.invoke(messages)

    @agent_v2.tool
    def search_documents(query: str) -> str:
        """문서를 검색한다."""
        searches.append(query)
        return json.dumps({"status": "found", "rewrites": 0, "evidence": [{
            "text": "잠긴 계정으로 로그인하면 관리자에게 문의하라는 문구를 표시한다.",
            "source": "login_requirements.pdf", "page": 1,
        }]}, ensure_ascii=False)

    question = "잠긴 계정으로 접근하면 어떤 문구를 표시해야 해?"
    result = agent_v2.build_workflow(DraftThenReal(), reviewer, search_documents).invoke(
        {"question": question, "messages": [HumanMessage(content=question)]}, config={"recursion_limit": 20})

    assert result["revisions"] == 1
    assert set(agent_v2.CITATION.findall(result["answer"])) == {LOGIN_1}
    assert len(searches) == 1


# ---------------------------------------------------------------------------
# 검색 품질
# ---------------------------------------------------------------------------


@needs_pdfs
@pytest.mark.parametrize("question, source", [(CASES[0].question, LOGIN_1), (CASES[1].question, QA_1)],
                         ids=["V2-01", "V2-02"])
def test_real_search_ranks_the_expected_page_first(question, source):
    search = rag.build_search_tool(lambda question, query, evidence: {"relevant": True, "rewrite": ""})

    first = json.loads(search.invoke({"query": question}))["evidence"][0]

    assert f"[{first['source']} p.{first['page']}]" == source
