"""문서 검색 테스트. 외부 API를 호출하지 않는다.

교육용 PDF는 배포 자료라 git에 없다. data/documents/에 PDF가 없으면 해당 테스트는 건너뛴다.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import rag

needs_pdfs = pytest.mark.skipif(
    not list(rag.DOCUMENTS.glob("*.pdf")), reason="data/documents/에 PDF가 없습니다."
)


@pytest.fixture
def long_documents(tmp_path, monkeypatch):
    """이름만 있는 PDF 두 개. 로더는 긴 페이지, 빈 페이지, 짧은 페이지를 돌려준다."""
    for name in ("b.pdf", "a.pdf"):
        (tmp_path / name).touch()
    (tmp_path / "memo.txt").write_text("PDF가 아닌 파일", encoding="utf-8")

    class FakeLoader:
        def __init__(self, path):
            self.path = path

        def load(self):
            texts = ["잠긴 계정은 접속을 거절한다. " * 100, "", "마지막 페이지"]
            return [Document(page_content=text, metadata={"source": str(self.path), "page": i})
                    for i, text in enumerate(texts)]

    monkeypatch.setattr(rag, "PyPDFLoader", FakeLoader)
    return tmp_path


# --- Q1: load_chunks ---


@needs_pdfs
def test_course_pdfs_have_file_name_and_one_based_pages():
    pages = {(c.metadata["source"], c.metadata["page"]) for c in rag.load_chunks()}

    assert pages == {
        ("login_requirements.pdf", 1), ("login_requirements.pdf", 2),
        ("qa_rules.pdf", 1), ("qa_rules.pdf", 2),
    }


@needs_pdfs
def test_page_number_matches_the_page_content():
    text = {}
    for c in rag.load_chunks():
        key = (c.metadata["source"], c.metadata["page"])
        text[key] = text.get(key, "") + c.page_content

    assert "관리자에게 문의" in text["login_requirements.pdf", 1]
    assert "빈 비밀번호" in text["login_requirements.pdf", 2]
    assert "미검증" in text["qa_rules.pdf", 1]
    assert "정상 로그인" in text["qa_rules.pdf", 2]


def test_long_page_is_split_and_keeps_its_page_number(long_documents):
    chunks = rag.load_chunks(long_documents)
    first_page = [c for c in chunks if c.metadata["source"] == "a.pdf" and c.metadata["page"] == 1]

    assert len(first_page) > 1
    assert all(len(c.page_content) <= rag.CHUNK_SIZE for c in first_page)


def test_blank_page_is_skipped_without_shifting_page_numbers(long_documents):
    chunks = rag.load_chunks(long_documents)

    assert {c.metadata["page"] for c in chunks} == {1, 3}


def test_chunk_ids_are_unique_and_stable(long_documents):
    ids = [c.metadata["chunk_id"] for c in rag.load_chunks(long_documents)]

    assert len(ids) == len(set(ids))
    assert ids == [c.metadata["chunk_id"] for c in rag.load_chunks(long_documents)]


def test_non_pdf_files_are_ignored_and_pdfs_are_loaded_in_sorted_order(long_documents):
    chunks = rag.load_chunks(long_documents)
    sources = [c.metadata["source"] for c in chunks]

    assert set(sources) == {"a.pdf", "b.pdf"}
    assert list(dict.fromkeys(sources)) == ["a.pdf", "b.pdf"]


def test_directory_without_pdfs_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        rag.load_chunks(tmp_path)


def test_directory_with_only_non_pdf_files_is_reported(tmp_path):
    (tmp_path / "memo.txt").write_text("PDF가 아닌 파일", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        rag.load_chunks(tmp_path)


# --- Q1: build_index ---


@pytest.fixture
def make_index():
    """build_index로 만든 Chroma 컬렉션을 테스트 종료 시 정리한다."""
    created = []

    def _build(directory):
        vector, keyword = rag.build_index(
            directory, embeddings=DeterministicFakeEmbedding(size=16)
        )
        created.append(vector.vectorstore)
        return vector, keyword

    yield _build
    for store in created:
        store.delete_collection()


def test_chroma_and_bm25_hold_the_same_chunks(long_documents, make_index):
    vector, keyword = make_index(long_documents)
    stored = vector.vectorstore.get()
    in_chroma = {m["chunk_id"]: (text, m["source"], m["page"])
                 for text, m in zip(stored["documents"], stored["metadatas"])}
    in_bm25 = {d.metadata["chunk_id"]: (d.page_content, d.metadata["source"], d.metadata["page"])
               for d in keyword.docs}

    assert in_chroma == in_bm25
    assert set(stored["ids"]) == set(in_bm25)


def test_build_index_retrievers_return_at_most_six_chunks(long_documents, make_index):
    vector, keyword = make_index(long_documents)

    vector_results = vector.invoke("잠긴 계정")
    keyword_results = keyword.invoke("잠긴 계정")

    assert len(vector_results) == 6
    assert len(keyword_results) == 6


def test_build_index_handles_fewer_than_six_chunks(tmp_path, monkeypatch, make_index):
    (tmp_path / "short.pdf").touch()

    class ShortLoader:
        def __init__(self, path):
            self.path = path

        def load(self):
            return [
                Document(page_content="잠긴 계정은 접속을 거절한다.", metadata={"source": str(self.path), "page": 0}),
                Document(page_content="빈 비밀번호는 허용하지 않는다.", metadata={"source": str(self.path), "page": 1}),
            ]

    monkeypatch.setattr(rag, "PyPDFLoader", ShortLoader)

    vector, keyword = make_index(tmp_path)

    assert len(vector.vectorstore.get()["ids"]) == 2
    assert len(vector.invoke("잠긴 계정")) == 2
    assert len(keyword.invoke("잠긴 계정")) == 2


# --- Q2: hybrid_search ---


class FakeRetriever:
    """정해 둔 순서대로 청크를 돌려주고 받은 검색어를 기록한다."""

    def __init__(self, *chunks):
        self.chunks = list(chunks)
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return list(self.chunks)


def chunk(chunk_id, text=None):
    # 두 검색기는 같은 청크를 서로 다른 객체로 돌려주므로 매번 새로 만든다.
    return Document(page_content=text or f"{chunk_id} 본문",
                    metadata={"source": "a.pdf", "page": 1, "chunk_id": chunk_id})


def hybrid_ids(vector, keyword):
    return [c.metadata["chunk_id"] for c in rag.hybrid_search("잠긴 계정", vector, keyword)]


def test_hybrid_search_sends_the_same_query_to_both_retrievers():
    vector, keyword = FakeRetriever(chunk("A")), FakeRetriever(chunk("B"))

    rag.hybrid_search("잠긴 계정", vector, keyword)

    assert vector.queries == keyword.queries == ["잠긴 계정"]


def test_chunk_found_by_both_retrievers_beats_single_first_places():
    # 역순위 점수 1/(60+순위): B는 1/62+1/62, A와 C는 1/61
    assert hybrid_ids(FakeRetriever(chunk("A"), chunk("B")),
                      FakeRetriever(chunk("C"), chunk("B")))[0] == "B"


def test_scores_are_summed_and_sorted_without_duplicates():
    # A 1/61+1/62 > C 1/63+1/61 > B 1/62 > D 1/63
    assert hybrid_ids(FakeRetriever(chunk("A"), chunk("B"), chunk("C")),
                      FakeRetriever(chunk("C"), chunk("A"), chunk("D"))) == ["A", "C", "B", "D"]


@pytest.mark.parametrize("vector_ids, keyword_ids", [("ABC", ""), ("", "ABC")])
def test_order_is_kept_when_only_one_retriever_finds_chunks(vector_ids, keyword_ids):
    assert hybrid_ids(FakeRetriever(*map(chunk, vector_ids)),
                      FakeRetriever(*map(chunk, keyword_ids))) == ["A", "B", "C"]


def test_chunks_with_the_same_text_but_different_ids_stay_separate():
    ids = hybrid_ids(FakeRetriever(chunk("A", "같은 본문")), FakeRetriever(chunk("B", "같은 본문")))

    assert sorted(ids) == ["A", "B"]


def test_merged_chunks_keep_their_text_and_source():
    [merged] = rag.hybrid_search("잠긴 계정", FakeRetriever(chunk("A")), FakeRetriever(chunk("A")))

    assert merged.page_content == "A 본문"
    assert merged.metadata == {"source": "a.pdf", "page": 1, "chunk_id": "A"}


def test_no_results_from_either_retriever_gives_an_empty_list():
    assert rag.hybrid_search("잠긴 계정", FakeRetriever(), FakeRetriever()) == []


# --- Q3: rerank ---


class FakeRanker:
    """본문마다 정해 둔 점수를 돌려주고 받은 쌍과 호출 횟수를 기록한다.

    실제 HuggingFaceCrossEncoder처럼 numpy float32 배열을 돌려준다.
    """

    def __init__(self, scores):
        self.scores = scores
        self.pairs = []
        self.calls = 0

    def score(self, pairs):
        self.calls += 1
        self.pairs.extend(tuple(pair) for pair in pairs)
        return np.array([self.scores[text] for _, text in pairs], dtype=np.float32)


def candidates(*texts):
    return [Document(page_content=text,
                     metadata={"source": f"{text}.pdf", "page": page, "chunk_id": f"{text}:p{page}"})
            for page, text in enumerate(texts, start=1)]


def reranked_texts(scores, **options):
    evidence = rag.rerank("잠긴 계정", candidates(*scores), FakeRanker(scores), **options)
    return [item["text"] for item in evidence]


def test_rerank_scores_all_question_and_text_pairs_in_one_call():
    ranker = FakeRanker({"A": 0.1, "B": 0.2})

    rag.rerank("잠긴 계정", candidates("A", "B"), ranker)

    assert ranker.pairs == [("잠긴 계정", "A"), ("잠긴 계정", "B")]
    assert ranker.calls == 1


def test_rerank_returns_the_top_three_by_score_by_default():
    assert reranked_texts({"A": 0.1, "B": 0.9, "C": 0.5, "D": 0.7}) == ["B", "D", "C"]


@pytest.mark.parametrize("limit, expected", [(1, ["B"]), (4, ["B", "D", "C", "A"]), (10, ["B", "D", "C", "A"])])
def test_rerank_returns_at_most_limit_items(limit, expected):
    assert reranked_texts({"A": 0.1, "B": 0.9, "C": 0.5, "D": 0.7}, limit=limit) == expected


def test_rerank_keeps_candidates_with_negative_scores():
    # Cross-Encoder 점수는 음수일 수 있다. 관련성 판정은 Q5의 검색 그래프가 맡는다.
    assert reranked_texts({"A": -9.0, "B": -1.0}) == ["B", "A"]


def test_rerank_accepts_tied_scores():
    assert sorted(reranked_texts({"A": 0.5, "B": 0.5})) == ["A", "B"]


def test_rerank_evidence_has_text_source_and_page_and_is_json_ready():
    scores = {"A": 0.1, "B": 0.9}

    evidence = rag.rerank("잠긴 계정", candidates("A", "B"), FakeRanker(scores))

    # Q4의 search_documents가 JSON으로 내보내므로 왕복한 값으로 확인한다.
    restored = json.loads(json.dumps(evidence, ensure_ascii=False))
    assert [(e["text"], e["source"], e["page"]) for e in restored] == [("B", "B.pdf", 2), ("A", "A.pdf", 1)]


def test_rerank_without_candidates_gives_an_empty_list_without_scoring():
    ranker = FakeRanker({})

    assert rag.rerank("잠긴 계정", [], ranker) == []
    assert ranker.calls == 0


@pytest.mark.parametrize("limit", [0, -1])
def test_rerank_with_non_positive_limit_gives_an_empty_list_without_scoring(limit):
    ranker = FakeRanker({"A": 0.1, "B": 0.9})

    assert rag.rerank("잠긴 계정", candidates("A", "B"), ranker, limit=limit) == []
    assert ranker.calls == 0


def test_rerank_rejects_a_score_count_that_differs_from_the_candidates():
    class ShortRanker:
        def score(self, pairs):
            return np.array([0.5], dtype=np.float32)

    with pytest.raises(ValueError):
        rag.rerank("잠긴 계정", candidates("A", "B"), ShortRanker())


# --- Q4: build_search_tool ---


@pytest.fixture
def search_setup(monkeypatch):
    """색인, 리랭커, 검색 그래프를 가짜로 바꾸고 사용 기록을 돌려준다.

    검색 그래프의 재검색 로직은 Q5에서 구현하므로 여기서는 한 번 검색한 결과를 그대로 돌려준다.
    """
    log = SimpleNamespace(indexes=[], rankers=0, reviews=[], states=[])

    def build_index(directory):
        log.indexes.append(directory)
        found = candidates("빈 비밀번호", "잠긴 계정")
        return FakeRetriever(*found), FakeRetriever(*found)

    def cross_encoder(**options):
        log.rankers += 1
        return FakeRanker({"빈 비밀번호": 0.1, "잠긴 계정": 0.9})

    def build_search_graph(retrieve, review):
        log.reviews.append(review)

        def invoke(state, *args, **kwargs):
            log.states.append(dict(state))
            evidence = retrieve(state["query"])
            return {**state, "evidence": evidence,
                    "result": {"status": "found", "evidence": evidence, "rewrites": 0}}

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(rag, "build_index", build_index)
    monkeypatch.setattr(rag, "HuggingFaceCrossEncoder", cross_encoder)
    monkeypatch.setattr(rag, "build_search_graph", build_search_graph)
    return log


def test_search_tool_name_matches_the_name_agent_v2_looks_for():
    # agent_v2의 route_model과 allowed_citations가 이 이름으로 문서 검색 결과를 찾는다.
    assert rag.build_search_tool(review=None).name == "search_documents"


def test_search_tool_returns_only_the_graph_result_as_json(search_setup, tmp_path):
    search = rag.build_search_tool(review=None, directory=tmp_path)

    output = search.invoke({"query": "잠긴 계정"})

    assert json.loads(output) == {
        "status": "found",
        "evidence": [{"text": "잠긴 계정", "source": "잠긴 계정.pdf", "page": 2},
                     {"text": "빈 비밀번호", "source": "빈 비밀번호.pdf", "page": 1}],
        "rewrites": 0,
    }
    assert "잠긴 계정" in output  # 한글을 유니코드 이스케이프로 바꾸지 않는다.


def test_search_tool_starts_every_search_from_the_original_query(search_setup, tmp_path):
    def review(question, query, evidence):
        raise AssertionError("가짜 그래프는 review를 호출하지 않는다.")

    search = rag.build_search_tool(review, directory=tmp_path)
    search.invoke({"query": "첫 질문"})
    search.invoke({"query": "다음 질문"})

    assert search_setup.states == [
        {"original": "첫 질문", "query": "첫 질문", "rewrites": 0},
        {"original": "다음 질문", "query": "다음 질문", "rewrites": 0},
    ]
    assert all(used is review for used in search_setup.reviews)


def test_search_tool_prepares_the_index_and_ranker_once_on_first_use(search_setup, tmp_path):
    search = rag.build_search_tool(review=None, directory=tmp_path)
    assert (search_setup.indexes, search_setup.rankers) == ([], 0)

    search.invoke({"query": "첫 질문"})
    search.invoke({"query": "다음 질문"})

    assert (search_setup.indexes, search_setup.rankers) == ([tmp_path], 1)


def test_search_tool_returns_up_to_four_pieces_of_evidence(search_setup, tmp_path, monkeypatch):
    # 은어 질문은 리랭커 점수가 모두 0에 가까워 정답이 4위로 밀릴 수 있다(V2-05).
    found = candidates("A", "B", "C", "D", "E")
    monkeypatch.setattr(rag, "build_index", lambda directory: (FakeRetriever(*found), FakeRetriever(*found)))
    monkeypatch.setattr(rag, "HuggingFaceCrossEncoder", lambda **options: FakeRanker(
        {"A": 0.1, "B": 0.5, "C": 0.4, "D": 0.3, "E": 0.2}))

    output = rag.build_search_tool(review=None, directory=tmp_path).invoke({"query": "잠긴 계정"})

    assert [e["text"] for e in json.loads(output)["evidence"]] == ["B", "C", "D", "E"]
