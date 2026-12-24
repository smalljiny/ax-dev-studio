"""문서 검색 테스트. 외부 API를 호출하지 않는다.

교육용 PDF는 배포 자료라 git에 없다. data/documents/에 PDF가 없으면 해당 테스트는 건너뛴다.
"""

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
