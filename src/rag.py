import json
import threading

from search_flow import build_search_graph
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = PROJECT_ROOT / "data" / "documents"
EMBEDDING_MODEL = "text-embedding-3-small"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
EVIDENCE_LIMIT = 4


def load_chunks(directory=DOCUMENTS):
    """PDF 페이지를 청크로 나누고 출처·페이지·청크 ID를 붙인다."""
    paths = sorted(Path(directory).glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"PDF 문서가 없습니다: {directory}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for path in paths:
        for page in PyPDFLoader(str(path)).load():
            number = page.metadata["page"] + 1  # PyPDFLoader는 0부터 센다.
            for order, text in enumerate(splitter.split_text(page.page_content), start=1):
                chunks.append(Document(page_content=text, metadata={
                    "source": path.name,
                    "page": number,
                    "chunk_id": f"{path.name}:p{number}:c{order}",
                }))
    return chunks


def build_index(directory=DOCUMENTS, embeddings=None):
    chunks = load_chunks(directory)
    ids = [doc.metadata["chunk_id"] for doc in chunks]
    vector = Chroma.from_documents(
        chunks, embedding=embeddings if embeddings is not None else OpenAIEmbeddings(model=EMBEDDING_MODEL),
        ids=ids, collection_name="course_v2",
    )
    keyword = BM25Retriever.from_documents(chunks, k=min(6, len(chunks)))
    return vector.as_retriever(search_kwargs={"k": min(6, len(chunks))}), keyword


def hybrid_search(query, vector, keyword):
    """두 순위를 역순위 점수로 합치고 청크 ID 기준 중복을 제거한다."""
    # 두 검색기의 결과를 청크 ID로 합치고 순위 점수가 높은 후보를 정렬한다.
    vector_results = vector.invoke(query)
    keyword_results = keyword.invoke(query)

    scores = {}
    for rank, doc in enumerate(vector_results, start=1):
        chunk_id = doc.metadata["chunk_id"]
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)
    for rank, doc in enumerate(keyword_results, start=1):
        chunk_id = doc.metadata["chunk_id"]
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)

    seen = set()
    merged = []
    for doc in vector_results + keyword_results:
        chunk_id = doc.metadata["chunk_id"]
        if chunk_id not in seen:
            seen.add(chunk_id)
            merged.append((scores[chunk_id], doc))

    merged.sort(key=lambda x: -x[0])
    return [doc for _, doc in merged]


def rerank(query, candidates, ranker, limit=3):
    """Cross-Encoder 점수로 재정렬하고 근거와 출처를 반환한다."""
    # 질문·청크 쌍을 점수화하고 text, source, page가 담긴 상위 근거를 반환한다.
    if not candidates or limit <= 0:
        return []
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = ranker.score(pairs)

    scored_candidates = list(zip(scores, candidates, strict=True))
    scored_candidates.sort(key=lambda x: -x[0])
    return [{"text": doc.page_content, "source": doc.metadata["source"], "page": doc.metadata["page"]}
            for _, doc in scored_candidates[:limit]]


def build_search_tool(review, directory=DOCUMENTS):
    @tool
    def search_documents(query: str) -> str:
        """프로젝트 PDF에서 정책, 규정, 공략 등의 근거와 페이지를 검색한다."""
        nonlocal index, ranker
        with lock:  # 병렬 첫 검색이 인덱스를 동시에 만들지 않도록 한다.
            if index is None:
                index = build_index(directory)
            if ranker is None:
                ranker = HuggingFaceCrossEncoder(
                    model_name=RERANK_MODEL, model_kwargs={"device": "cpu"}
                )
        vector, keyword = index

        def retrieve(question):
            return rerank(question, hybrid_search(question, vector, keyword), ranker, limit=EVIDENCE_LIMIT)

        # build_search_graph(retrieve, review)를 만들고 invoke 결과의 result를 JSON으로 반환한다.
        # 입력 상태는 original=query, query=query, rewrites=0이다.
        graph = build_search_graph(retrieve, review)
        state = graph.invoke({"original": query, "query": query, "rewrites": 0})
        return json.dumps(state["result"], ensure_ascii=False)

    index = ranker = None
    lock = threading.Lock()
    return search_documents
