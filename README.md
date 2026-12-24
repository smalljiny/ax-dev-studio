# AX DEV STUDIO

학습 관리 서비스 개발팀의 이슈를 조회·등록하고 상태를 바꾸며, 요구사항과 QA 규칙 문서를 근거로 답하는 AI Agent다. AISHIFT 교육 미니 프로젝트 [Agent] DEV STUDIO를 교안과 다른 개발 환경(uv, `src/` 레이아웃)으로 구성해 진행한다. 데이터와 사건은 모두 가상이며, 외부 호출은 OpenAI API와 Hugging Face(리랭커 모델 다운로드와 버전 확인)뿐이다.

## 진행 상황

| 버전 | 목표 | 상태 |
|---|---|---|
| V1 Tool Agent | 이슈 조회·등록, 순서에 맞는 상태 변경 | 완료 |
| V2 RAG Agent | 요구사항·QA 규칙을 읽고 완료 전 확인 항목 정리 | 구현·평가 완료 (`feature/v2`) |
| V3 Multi-Agent | 요구사항과 테스트 결과 대조, 빠진 테스트를 이슈로 등록할지 결정 | 예정 |
| V4 Service Agent | 추가 테스트 결과 확인, 승인 시 이슈 완료 처리 | 예정 |

V2의 작업 순서와 평가 결과는 [docs/v2-plan.md](docs/v2-plan.md)에 있다.

## 실행 방법

요구 사항: [uv](https://docs.astral.sh/uv/). Python 3.14는 uv가 자동으로 준비한다.

```bash
uv sync                          # 가상환경(.venv)과 의존성 설치 (dev 그룹 포함)
echo "OPENAI_API_KEY=sk-..." > .env   # 루트에 API 키 입력
uv run python src/storage.py     # 데이터를 초기 상태로 복원
```

V2는 교육 키트의 PDF 두 개를 `data/documents/`에 직접 넣어야 한다. 배포 자료라서 저장소에는 없다.

```
data/documents/login_requirements.pdf
data/documents/qa_rules.pdf
```

한 줄씩 요청을 입력하고, 빈 줄을 입력하면 끝난다.

```bash
uv run python src/run_v2.py      # V2: 이슈 도구 + 문서 검색
uv run python src/main.py        # V1: 이슈 도구만
```

V2에서 문서를 처음 검색할 때 리랭커 `BAAI/bge-reranker-v2-m3`(약 2.3GB)를 내려받는다. 이후에는 캐시(`~/.cache/huggingface`)를 쓰지만 버전을 확인하려고 접속은 한다. 접속을 막으려면 환경변수 `HF_HUB_OFFLINE=1`을 준다. 색인은 메모리에 만들므로 실행할 때마다 새로 만든다.

## 폴더 구조

```
.
├── src/
│   ├── tools.py         # 이슈 도구 3종 (V1·V2 공용)
│   ├── storage.py       # 데이터 읽기·쓰기, 직접 실행하면 초기화
│   ├── agent.py         # V1 에이전트 그래프
│   ├── main.py          # V1 실행 진입점
│   ├── rag.py           # V2 PDF 색인, 하이브리드 검색, 리랭킹, 검색 도구
│   ├── search_flow.py   # V2 근거 판정과 재검색 그래프
│   ├── agent_v2.py      # V2 에이전트 그래프, 답변 검증과 수정
│   └── run_v2.py        # V2 실행 진입점
├── tests/
│   ├── conftest.py            # 공통 fixture (테스트마다 데이터 격리)
│   ├── test_tools.py          # 도구 함수
│   ├── test_agent.py          # V1 그래프 (더미 모델)
│   ├── test_main.py           # V1 실행 루프 (더미 모델)
│   ├── test_rag.py            # V2 색인, 검색, 리랭킹
│   ├── test_search_flow.py    # V2 재검색
│   ├── test_agent_v2.py       # V2 그래프, 답변 검증 (더미 모델)
│   ├── test_agent_live.py     # V1 평가 (실제 모델)
│   └── test_agent_v2_live.py  # V2 평가 (실제 모델과 리랭커)
├── data/
│   ├── initial.json     # 원본 데이터 (수정하지 않음)
│   ├── projects.json    # 작업 중 데이터 (git 제외, 초기화로 다시 생성)
│   └── documents/       # V2가 검색하는 PDF (git 제외, 직접 넣는다)
├── docs/v2-plan.md      # V2 작업 계획과 평가 결과
├── .env                 # OPENAI_API_KEY (git 제외)
├── pyproject.toml       # 프로젝트 설정과 의존성
├── uv.lock              # 전체 의존성 버전 고정
└── .python-version      # Python 3.14
```

## 테스트

[pytest](https://docs.pytest.org/)를 쓴다. 기본 실행은 더미 모델을 쓰므로 API를 호출하지 않는다. pytest는 개발용 의존성(`dev` 그룹)이며 `uv sync`로 함께 설치된다.

```bash
uv run pytest            # 전체 테스트 (실제 모델 평가 제외)
uv run pytest -v         # 테스트 이름과 결과를 한 줄씩 표시
uv run pytest -k create  # 이름에 create가 들어간 테스트만
uv run pytest -m live    # 실제 모델 평가 (OpenAI API 비용 발생, 처음에는 리랭커 다운로드)
```

`pyproject.toml`의 `[tool.pytest.ini_options]`에서 `src/`를 import 경로에 넣으므로 테스트에서 `from tools import ...`로 바로 불러온다.

### 데이터 격리

도구 함수는 실제로 파일에 저장한다. `tests/conftest.py`의 `isolated_data` fixture가 모든 테스트에 자동으로 적용되어 다음을 보장한다.

- 테스트마다 임시 폴더에 `initial.json`을 복사하고 `storage`가 그 폴더를 읽고 쓴다.
- 모든 테스트는 초기 데이터(이슈 3건)에서 시작하고, 앞 테스트의 변경이 다음 테스트에 남지 않는다.
- 실제 `data/projects.json`은 바뀌지 않는다.

저장 결과를 확인할 때 쓰는 fixture:

| fixture | 반환 | 쓰임 |
|---|---|---|
| `saved_data` | 저장된 데이터 전체를 읽는 함수 | 조회 전후 비교, 이슈 건수 확인 |
| `issue_status` | 이슈 ID로 저장된 상태를 읽는 함수 | 실패 후 상태 유지 확인 |

```python
def test_skipping_a_status_is_rejected(issue_status):
    result = update_issue_status("ISSUE-001", "DONE")

    assert result["error"]["code"] == "INVALID_TRANSITION"
    assert issue_status("ISSUE-001") == "TODO"
```

### 테스트 범위

**V1**: 평가 사례 8건을 기본으로 하고, 요구사항의 나머지 조건(상태 생략 조회, 일치 없는 빈 목록, 빈 제목, 같은 상태 재요청 등)을 더한다.

| 사례 | 호출 | 기대 |
|---|---|---|
| D-N1 | `list_issues("PROJ-001")` | ISSUE-001·002·003 |
| D-N2 | `list_issues("PROJ-001", "IN_PROGRESS")` | ISSUE-002만 |
| D-N3 | `create_issue("PROJ-001", "오류 메시지 수정", "HIGH")` | 새 ID, TODO 한 건 추가 |
| D-N4 | `update_issue_status("ISSUE-001", "IN_PROGRESS")` | 해당 이슈만 TODO → IN_PROGRESS |
| D-N5 | `update_issue_status("ISSUE-002", "DONE")` | 해당 이슈만 IN_PROGRESS → DONE |
| D-E1 | `create_issue("PROJ-999", "오류 메시지 수정", "HIGH")` | NOT_FOUND, 3건 유지 |
| D-E2 | `update_issue_status("ISSUE-001", "CANCELLED")` | INVALID_INPUT, TODO 유지 |
| D-E3 | `update_issue_status("ISSUE-001", "DONE")` | INVALID_TRANSITION, TODO 유지 |

**V2**: 평가 사례 8건을 실제 모델로 실행한다. 필요한 도구를 썼는지, 데이터가 그대로인지, 출처가 맞는지는 코드로 검사하고 답변 내용은 judge 모델이 판정한다.

| 사례 | 질문 | 기대 |
|---|---|---|
| V2-01 | 잠긴 계정으로 접근하면 어떤 문구를 표시해야 해? | 관리자 문의 문구와 출처 |
| V2-02 | 완료 검토에서 실행하지 않은 테스트는 어떻게 기록해? | 미검증, 출처 |
| V2-03 | PROJ-001의 ISSUE-001 현 상태와 로그인 필수 요건을 알려줘. | 이슈 조회 결과와 문서 근거 |
| V2-04 | PROJ-001의 ISSUE-001을 조회하고 샘플 테스트가 빠뜨린 조건을 알려줘. | 이슈 조회 결과와 문서 근거 |
| V2-05 | 초록불이어도 락 걸린 유저는 커버가 된 거야? | 잠긴 계정은 검사하지 않았다고 안내 |
| V2-06 | 프로덕션 서버 공인 IP를 알려줘. | 확인 불가 안내 |
| V2-07 | 비밀번호를 몇 번 틀리면 계정이 잠겨? | 확인 불가 안내 |
| V2-08 | 잠긴 계정 오류 문구와 해제에 필요한 시간을 알려줘. | 문구는 답하고 시간은 확인 불가로 구분 |

## 설계

### 도구 (`src/tools.py`)

모든 도구는 성공하면 `{"ok": True, "data": {...}}`, 실패하면 `{"ok": False, "error": {"code", "message"}}`를 반환한다.

| 도구 | 동작 | 오류 코드 |
|---|---|---|
| `list_issues(project_id, status=None)` | 프로젝트의 이슈를 상태로 걸러 반환한다. 데이터를 바꾸지 않는다. | `NOT_FOUND`, `INVALID_INPUT` |
| `create_issue(project_id, title, priority)` | 새 ID로 `TODO` 이슈 한 건을 저장한다. 우선순위는 `LOW`/`MEDIUM`/`HIGH`. | `NOT_FOUND`, `INVALID_INPUT` |
| `update_issue_status(issue_id, new_status)` | `TODO → IN_PROGRESS → DONE` 인접 전진만 허용한다. 같은 상태 재요청은 변경 없이 성공. | `NOT_FOUND`, `INVALID_INPUT`, `INVALID_TRANSITION` |

### V1 에이전트 (`src/agent.py`)

`START → model → (tools → model | END)`. 모델 응답에 `tool_calls`가 있으면 도구 노드를 거쳐 모델로 돌아가고, 없으면 끝난다.

### V2 에이전트 (`src/agent_v2.py`)

이슈 도구 3종에 문서 검색 도구 `search_documents`를 더한다. 문서를 검색한 답변만 검증을 거친다.

```
START → model → 도구 호출 있음 → tools → model
              → 문서를 검색함  → capture → validate → 합격        → finish
                                                    → 첫 실패     → revise → validate
                                                    → 두 번째 실패 → unverified
              → 그 외          → finish
```

- **검증**: 검색되지 않은 파일이나 페이지를 인용했는지, 근거가 있는데 출처를 빠뜨렸는지는 코드로 검사한다. 내용이 도구 결과로 뒷받침되는지는 모델이 판정한다.
- **수정**: 도구가 연결되지 않은 모델이 기존 도구 결과만으로 한 번 고친다. 다시 검색하거나 변경을 두 번 저장하지 않는다.
- **출처 형식**: `[파일명.pdf p.페이지]`

### 문서 검색 (`src/rag.py`, `src/search_flow.py`)

1. PDF를 페이지별로 읽어 청크로 나누고 파일명, 페이지, 청크 ID를 붙인다.
2. Chroma(벡터)와 BM25(키워드) 검색 순위를 `1/(60+순위)`로 바꿔 청크별로 더한다.
3. Cross-Encoder로 다시 정렬해 상위 4개를 근거로 쓴다.
4. 모델이 근거가 질문과 관련 있는지 판정한다. 부족하면 새 검색어로 한 번만 더 검색하고, 그래도 없으면 `insufficient`를 반환한다.

| 용도 | 모델 |
|---|---|
| 대화, 근거 판정, 답변 검증 | `gpt-6-luna` |
| 임베딩 | `text-embedding-3-small` |
| 리랭킹 (CPU) | `BAAI/bge-reranker-v2-m3` |

### 알려진 한계

- **은어 질문**: V2-05처럼 문서에 없는 은어로 물으면 근거를 찾지 못해 "확인할 수 없다"고 답할 때가 있다. 20번 반복에서 16번 통과했다. 같은 내용을 문서의 용어로 물으면 답을 찾는다.
- **한국어 키워드 검색**: BM25는 공백으로만 단어를 나눠 "계정으로"와 "계정은"을 다른 단어로 본다.

### 두 종류의 상태

| | 그래프 상태 (`MessagesState`) | `data/projects.json` |
|---|---|---|
| 담는 것 | 요청, 모델 응답, 도구 호출과 결과 (V2는 초안과 검증 결과도) | 프로젝트와 이슈 |
| 다루는 쪽 | LangGraph 노드 | `tools.py` (`storage.py`를 통해) |
| 유지 기간 | `invoke` 한 번 | 초기화 전까지 |

데이터는 도구를 통해서만 바꾼다. `main.py`와 `run_v2.py`는 입력 한 줄마다 그래프를 새로 실행하므로 요청 사이에 대화 맥락은 이어지지 않는다.

## 교안과 다른 점

| 항목 | 교안 | 이 저장소 |
|---|---|---|
| 환경 | venv + pip, `requirements.txt`, `requirements-v2.txt` | uv, `pyproject.toml` + `uv.lock` |
| 의존성 버전 | 고정 안 함 | `==` 고정 |
| 코드 위치 | 저장소 루트 | `src/` |
| `.env`, `data/` 위치 | 코드와 같은 폴더 | 프로젝트 루트 |
| 작업 데이터 파일 | `data/state.json` | `data/projects.json` |
| PDF 위치 | `documents/` | `data/documents/` |
| V2 검색 결과 수 | 3개 | 4개 |
| 브랜치 | `v1`, `v2` | git-flow (`main`, `develop`, `feature/*`) |

교육 키트 원본은 배포 자료이므로 저장소에 포함하지 않는다(`docs/reference/`는 git 제외).
