# AX DEV STUDIO

학습 관리 서비스 개발팀의 이슈를 조회·등록하고 상태를 바꾸는 AI Agent다. AISHIFT 교육 미니 프로젝트 [Agent] DEV STUDIO를 교안과 다른 개발 환경(uv, `src/` 레이아웃)으로 구성해 진행한다. 데이터와 사건은 모두 가상이며, 외부 호출은 OpenAI API뿐이다.

## 진행 상황

| 버전 | 목표 | 상태 |
|---|---|---|
| V1 Tool Agent | 이슈 조회·등록, 순서에 맞는 상태 변경 | 진행 중 (`feature/v1`) |
| V2 RAG Agent | 요구사항·QA 규칙을 읽고 완료 전 확인 항목 정리 | 예정 |
| V3 Multi-Agent | 요구사항과 테스트 결과 대조, 빠진 테스트를 이슈로 등록할지 결정 | 예정 |
| V4 Service Agent | 추가 테스트 결과 확인, 승인 시 이슈 완료 처리 | 예정 |

### V1 작업 현황

- [x] uv 프로젝트 구성 (Python 3.14, 의존성 `==` 고정)
- [x] 실행 파일(`main.py`, `storage.py`)의 경로를 프로젝트 루트 기준으로 수정
- [x] 작업 데이터 파일 이름 변경: `data/state.json` → `data/projects.json`
- [x] pytest 테스트 환경 구성 (`tests/`, 데이터 격리 fixture)
- [ ] 도구 함수 테스트 작성 (TDD: 테스트 먼저, 구현은 그다음)
- [ ] `src/tools.py`: `list_issues`, `create_issue`, `update_issue_status`
- [ ] `src/agent.py`: `build_agent()` LangGraph 그래프
- [ ] 평가 사례 8건 확인 (정상 5건, 오류 3건)
- [ ] `.env.example` 추가

## 실행 방법

요구 사항: [uv](https://docs.astral.sh/uv/). Python 3.14는 uv가 자동으로 준비한다.

```bash
uv sync                          # 가상환경(.venv)과 의존성 설치 (dev 그룹 포함)
echo "OPENAI_API_KEY=sk-..." > .env   # 루트에 API 키 입력
uv run python src/storage.py     # 데이터를 초기 상태로 복원
uv run python src/main.py        # 한 줄씩 요청을 입력해 에이전트 실행 (빈 줄로 종료)
```

## 폴더 구조

```
.
├── src/                 # 소스 코드
│   ├── tools.py         # 이슈 도구 3종 (구현 예정)
│   ├── agent.py         # LangGraph 에이전트 그래프 (구현 예정)
│   ├── storage.py       # 데이터 읽기·쓰기, 직접 실행하면 초기화
│   └── main.py          # 대화형 실행 진입점
├── tests/
│   ├── conftest.py      # 공통 fixture (테스트마다 데이터 격리)
│   └── test_tools.py    # 도구 함수 테스트
├── data/
│   ├── initial.json     # 원본 데이터 (수정하지 않음)
│   └── projects.json    # 작업 중 데이터 (git 제외, 초기화로 다시 생성)
├── .env                 # OPENAI_API_KEY (git 제외)
├── pyproject.toml       # 프로젝트 설정과 의존성
├── uv.lock              # 전체 의존성 버전 고정
└── .python-version      # Python 3.14
```

## 테스트

[pytest](https://docs.pytest.org/)로 도구 함수를 테스트한다. pytest는 개발용 의존성(`dev` 그룹)이며 `uv sync`로 함께 설치된다.

```bash
uv run pytest            # 전체 테스트
uv run pytest -v         # 테스트 이름과 결과를 한 줄씩 표시
uv run pytest -k create  # 이름에 create가 들어간 테스트만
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

평가 사례 8건을 기본으로 하고, 요구사항의 나머지 조건(상태 생략 조회, 일치 없는 빈 목록, 빈 제목, 같은 상태 재요청 등)을 더한다.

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

## 설계

### 도구 (`src/tools.py`)

모든 도구는 성공하면 `{"ok": True, "data": {...}}`, 실패하면 `{"ok": False, "error": {"code", "message"}}`를 반환한다.

| 도구 | 동작 | 오류 코드 |
|---|---|---|
| `list_issues(project_id, status=None)` | 프로젝트의 이슈를 상태로 걸러 반환한다. 데이터를 바꾸지 않는다. | `NOT_FOUND`, `INVALID_INPUT` |
| `create_issue(project_id, title, priority)` | 새 ID로 `TODO` 이슈 한 건을 저장한다. 우선순위는 `LOW`/`MEDIUM`/`HIGH`. | `NOT_FOUND`, `INVALID_INPUT` |
| `update_issue_status(issue_id, new_status)` | `TODO → IN_PROGRESS → DONE` 인접 전진만 허용한다. 같은 상태 재요청은 변경 없이 성공. | `NOT_FOUND`, `INVALID_INPUT`, `INVALID_TRANSITION` |

### 에이전트 (`src/agent.py`)

`START → model → (tools → model | END)`. 모델 응답에 `tool_calls`가 있으면 도구 노드를 거쳐 모델로 돌아가고, 없으면 끝난다.

### 두 종류의 상태

| | 그래프 상태 (`MessagesState`) | `data/projects.json` |
|---|---|---|
| 담는 것 | 요청, 모델 응답, 도구 호출과 결과 | 프로젝트와 이슈 |
| 다루는 쪽 | LangGraph 노드 | `tools.py` (`storage.py`를 통해) |
| 유지 기간 | `invoke` 한 번 | 초기화 전까지 |

데이터는 도구를 통해서만 바꾼다. `main.py`는 입력 한 줄마다 그래프를 새로 실행하므로 요청 사이에 대화 맥락은 이어지지 않는다.

## 교안과 다른 점

| 항목 | 교안 | 이 저장소 |
|---|---|---|
| 환경 | venv + pip, `requirements.txt` | uv, `pyproject.toml` + `uv.lock` |
| 의존성 버전 | 고정 안 함 | `==` 고정 |
| 코드 위치 | 저장소 루트 | `src/` |
| `.env`, `data/` 위치 | 코드와 같은 폴더 | 프로젝트 루트 |
| 작업 데이터 파일 | `data/state.json` | `data/projects.json` |
| 브랜치 | `v1` | git-flow (`main`, `develop`, `feature/v1`) |

교육 키트 원본은 배포 자료이므로 저장소에 포함하지 않는다(`docs/reference/`는 git 제외).
