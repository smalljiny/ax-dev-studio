"""Q5 재검색 그래프 테스트. 검색과 근거 판정을 정해 둔 값으로 바꿔 API 없이 확인한다."""

import pytest

from search_flow import build_search_graph

EVIDENCE = [{"text": "관리자에게 문의", "source": "login_requirements.pdf", "page": 1}]
UNRELATED = [{"text": "다른 내용", "source": "qa_rules.pdf", "page": 2}]


class FakeSearch:
    """검색 결과와 판정을 차례로 돌려주고 받은 값을 기록한다."""

    def __init__(self, *steps):
        # steps: (검색 결과, 관련 여부, 제안 검색어)
        self.steps = list(steps)
        self.queries = []
        self.reviews = []

    def retrieve(self, query):
        assert len(self.queries) < len(self.steps), f"예상보다 많이 검색했습니다: {query}"
        self.queries.append(query)
        return self.steps[len(self.queries) - 1][0]

    def review(self, question, query, evidence):
        self.reviews.append((question, query, evidence))
        _, relevant, rewrite = self.steps[len(self.reviews) - 1]
        return {"relevant": relevant, "rewrite": rewrite}

    def run(self, query="잠긴 계정"):
        graph = build_search_graph(self.retrieve, self.review)
        return graph.invoke({"original": query, "query": query, "rewrites": 0})["result"]


@pytest.mark.parametrize("suggestion", ["", "다른 검색어"])
def test_relevant_first_search_is_used_without_searching_again(suggestion):
    search = FakeSearch((EVIDENCE, True, suggestion))

    assert search.run() == {"status": "found", "evidence": EVIDENCE, "rewrites": 0}
    assert search.queries == ["잠긴 계정"]


def test_second_search_uses_the_suggested_query():
    search = FakeSearch((UNRELATED, False, "로그인 요구사항 잠긴 계정"), (EVIDENCE, True, ""))

    assert search.run() == {"status": "found", "evidence": EVIDENCE, "rewrites": 1}
    assert search.queries == ["잠긴 계정", "로그인 요구사항 잠긴 계정"]


def test_second_result_is_judged_against_the_original_question():
    search = FakeSearch((UNRELATED, False, "새 검색어"), (EVIDENCE, True, ""))

    search.run()

    assert search.reviews == [("잠긴 계정", "잠긴 계정", UNRELATED), ("잠긴 계정", "새 검색어", EVIDENCE)]


def test_empty_result_is_not_found_even_if_judged_relevant():
    search = FakeSearch(([], True, "새 검색어"), (EVIDENCE, True, ""))

    assert search.run() == {"status": "found", "evidence": EVIDENCE, "rewrites": 1}
    assert search.queries == ["잠긴 계정", "새 검색어"]


def test_search_stops_after_the_second_failure():
    search = FakeSearch((UNRELATED, False, "두 번째 검색어"), (UNRELATED, False, "세 번째 검색어"))

    assert search.run() == {"status": "insufficient", "evidence": [], "rewrites": 1}
    assert search.queries == ["잠긴 계정", "두 번째 검색어"]


@pytest.mark.parametrize("suggestion", ["잠긴 계정", "  잠긴 계정 ", "", "   "])
def test_same_or_blank_suggestion_stops_without_searching_again(suggestion):
    search = FakeSearch((UNRELATED, False, suggestion))

    assert search.run() == {"status": "insufficient", "evidence": [], "rewrites": 0}
    assert search.queries == ["잠긴 계정"]
