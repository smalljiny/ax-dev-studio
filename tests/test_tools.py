"""도구 함수 테스트.

docs/reference/EVALUATION.md의 평가 사례(D-N1~N5, D-E1~E3)와 도구 동작 명세를 검증한다.

실행 방법
- 전체: uv run pytest
- 함수별: uv run pytest tests/test_tools.py::TestListIssues
         (TestCreateIssue, TestUpdateIssueStatus도 같은 방식)

conftest.py의 isolated_data fixture가 테스트마다 초기 데이터를 준비한다.
- 초기 이슈: ISSUE-001(TODO, HIGH), ISSUE-002(IN_PROGRESS, MEDIUM), ISSUE-003(DONE, LOW)
- saved_data(): 지금 저장된 데이터 전체
- issue_status(issue_id): 저장된 이슈 상태

반환 형식 약속
- 성공: {"ok": True, "data": {...}}
- 실패: {"ok": False, "error": {"code": "NOT_FOUND" 등 대문자 코드, "message": ...}}
- list_issues 성공 data: {"issues": [이슈, ...]}
- create_issue 성공 data: {"issue": 새 이슈}
- update_issue_status 성공 data: {"issue_id", "previous_status", "new_status"}
"""

import pytest

import storage
from tools import create_issue, list_issues, update_issue_status

INITIAL_ISSUE_IDS = ["ISSUE-001", "ISSUE-002", "ISSUE-003"]


def issue_ids(issues):
    return [issue["id"] for issue in issues]


def assert_failure(result, code):
    assert result["ok"] is False
    assert result["error"]["code"] == code
    assert result["error"]["message"]


# ---------------------------------------------------------------------------
# 초기 데이터
# ---------------------------------------------------------------------------


def test_initial_data_matches_evaluation(saved_data):
    """EVALUATION.md 초기값: PROJ-001 학습 관리 서비스와 이슈 3건."""
    data = saved_data()

    assert data["projects"] == [{"id": "PROJ-001", "name": "학습 관리 서비스"}]
    assert [
        (i["id"], i["project_id"], i["title"], i["status"], i["priority"]) for i in data["issues"]
    ] == [
        ("ISSUE-001", "PROJ-001", "로그인 요구사항", "TODO", "HIGH"),
        ("ISSUE-002", "PROJ-001", "출석 화면", "IN_PROGRESS", "MEDIUM"),
        ("ISSUE-003", "PROJ-001", "초기 화면", "DONE", "LOW"),
    ]


# ---------------------------------------------------------------------------
# list_issues
# ---------------------------------------------------------------------------


class TestListIssues:
    def test_list_all_issues_of_project(self):
        """D-N1: 상태를 생략하면 프로젝트의 이슈를 모두 반환한다."""
        result = list_issues("PROJ-001")

        assert result["ok"] is True
        assert issue_ids(result["data"]["issues"]) == INITIAL_ISSUE_IDS

    def test_list_issues_filtered_by_status(self):
        """D-N2: 상태를 주면 그 상태의 이슈만 반환한다."""
        result = list_issues("PROJ-001", "IN_PROGRESS")

        assert result["ok"] is True
        assert issue_ids(result["data"]["issues"]) == ["ISSUE-002"]

    def test_listed_issue_has_id_title_status_priority(self):
        """명세: 목록의 각 이슈는 ID·제목·상태·우선순위를 담는다."""
        result = list_issues("PROJ-001", "TODO")

        issue = result["data"]["issues"][0]
        assert issue["id"] == "ISSUE-001"
        assert issue["title"] == "로그인 요구사항"
        assert issue["status"] == "TODO"
        assert issue["priority"] == "HIGH"

    def test_list_issues_of_unknown_project_is_not_found(self):
        """명세: 없는 프로젝트는 NOT_FOUND."""
        assert_failure(list_issues("PROJ-999"), "NOT_FOUND")

    @pytest.mark.parametrize("status", ["CANCELLED", "todo", "DOING"])
    def test_list_issues_with_unknown_status_is_invalid_input(self, status):
        """명세: 허용 목록 밖 상태는 INVALID_INPUT."""
        assert_failure(list_issues("PROJ-001", status), "INVALID_INPUT")

    def test_list_issues_returns_empty_list_when_nothing_matches(self, saved_data):
        """명세: 일치하는 이슈가 없으면 실패가 아니라 빈 목록이다."""
        data = saved_data()
        data["projects"].append({"id": "PROJ-002", "name": "이슈 없는 프로젝트"})
        storage.save_data(data)

        result = list_issues("PROJ-002")

        assert result["ok"] is True
        assert result["data"]["issues"] == []

    def test_list_issues_does_not_change_data(self, saved_data):
        """명세: list_issues는 읽기 전용이다."""
        before = saved_data()

        list_issues("PROJ-001")
        list_issues("PROJ-001", "DONE")
        list_issues("PROJ-999")
        list_issues("PROJ-001", "CANCELLED")

        assert saved_data() == before


# ---------------------------------------------------------------------------
# create_issue
# ---------------------------------------------------------------------------


class TestCreateIssue:
    def test_create_issue_adds_one_todo_issue(self, saved_data):
        """D-N3: 새 ID로 TODO 이슈 한 건을 추가한다."""
        result = create_issue("PROJ-001", "오류 메시지 수정", "HIGH")

        assert result["ok"] is True
        issue = result["data"]["issue"]
        assert issue["id"] not in INITIAL_ISSUE_IDS
        assert issue["project_id"] == "PROJ-001"
        assert issue["title"] == "오류 메시지 수정"
        assert issue["priority"] == "HIGH"
        assert issue["status"] == "TODO"

        saved_issues = saved_data()["issues"]
        assert issue_ids(saved_issues) == INITIAL_ISSUE_IDS + [issue["id"]]
        assert saved_issues[-1] == issue

    def test_created_issue_ids_do_not_collide(self):
        """명세: 연속으로 만들어도 기존 ID와 겹치지 않는다."""
        first = create_issue("PROJ-001", "첫 번째", "LOW")["data"]["issue"]["id"]
        second = create_issue("PROJ-001", "두 번째", "MEDIUM")["data"]["issue"]["id"]

        assert len({*INITIAL_ISSUE_IDS, first, second}) == 5

    def test_create_issue_in_unknown_project_is_not_found(self, saved_data):
        """D-E1: 없는 프로젝트는 NOT_FOUND이고 이슈 3건을 유지한다."""
        before = saved_data()

        result = create_issue("PROJ-999", "오류 메시지 수정", "HIGH")

        assert_failure(result, "NOT_FOUND")
        assert issue_ids(saved_data()["issues"]) == INITIAL_ISSUE_IDS
        assert saved_data() == before

    @pytest.mark.parametrize("title", ["", "   "])
    def test_create_issue_with_blank_title_is_invalid_input(self, saved_data, title):
        """명세: 빈 제목은 INVALID_INPUT이고 데이터를 바꾸지 않는다."""
        before = saved_data()

        assert_failure(create_issue("PROJ-001", title, "HIGH"), "INVALID_INPUT")
        assert saved_data() == before

    @pytest.mark.parametrize("priority", ["URGENT", "high", ""])
    def test_create_issue_with_unknown_priority_is_invalid_input(self, saved_data, priority):
        """명세: 허용 목록 밖 우선순위는 INVALID_INPUT이고 데이터를 바꾸지 않는다."""
        before = saved_data()

        assert_failure(create_issue("PROJ-001", "오류 메시지 수정", priority), "INVALID_INPUT")
        assert saved_data() == before


# ---------------------------------------------------------------------------
# update_issue_status
# ---------------------------------------------------------------------------


def assert_only_status_changed(before, after, issue_id, new_status):
    """대상 이슈의 상태만 바뀌고 나머지는 그대로인지 확인한다."""
    expected = [
        {**issue, "status": new_status} if issue["id"] == issue_id else issue
        for issue in before["issues"]
    ]
    assert after["issues"] == expected
    assert after["projects"] == before["projects"]


class TestUpdateIssueStatus:
    def test_update_todo_to_in_progress(self, saved_data):
        """D-N4: 해당 이슈만 TODO → IN_PROGRESS."""
        before = saved_data()

        result = update_issue_status("ISSUE-001", "IN_PROGRESS")

        assert result["ok"] is True
        assert result["data"] == {
            "issue_id": "ISSUE-001",
            "previous_status": "TODO",
            "new_status": "IN_PROGRESS",
        }
        assert_only_status_changed(before, saved_data(), "ISSUE-001", "IN_PROGRESS")

    def test_update_in_progress_to_done(self, saved_data):
        """D-N5: 해당 이슈만 IN_PROGRESS → DONE."""
        before = saved_data()

        result = update_issue_status("ISSUE-002", "DONE")

        assert result["ok"] is True
        assert result["data"] == {
            "issue_id": "ISSUE-002",
            "previous_status": "IN_PROGRESS",
            "new_status": "DONE",
        }
        assert_only_status_changed(before, saved_data(), "ISSUE-002", "DONE")

    def test_update_to_undefined_status_is_invalid_input(self, issue_status):
        """D-E2: 미정의 상태는 INVALID_INPUT이고 TODO를 유지한다."""
        result = update_issue_status("ISSUE-001", "CANCELLED")

        assert_failure(result, "INVALID_INPUT")
        assert issue_status("ISSUE-001") == "TODO"

    def test_skipping_a_status_is_invalid_transition(self, issue_status):
        """D-E3: 건너뛰기(TODO → DONE)는 INVALID_TRANSITION이고 TODO를 유지한다."""
        result = update_issue_status("ISSUE-001", "DONE")

        assert_failure(result, "INVALID_TRANSITION")
        assert issue_status("ISSUE-001") == "TODO"

    @pytest.mark.parametrize(
        ("issue_id", "new_status", "current"),
        [
            ("ISSUE-003", "IN_PROGRESS", "DONE"),
            ("ISSUE-003", "TODO", "DONE"),
            ("ISSUE-002", "TODO", "IN_PROGRESS"),
        ],
    )
    def test_going_backward_is_invalid_transition(self, issue_status, issue_id, new_status, current):
        """명세: 역행은 INVALID_TRANSITION이고 상태를 유지한다."""
        result = update_issue_status(issue_id, new_status)

        assert_failure(result, "INVALID_TRANSITION")
        assert issue_status(issue_id) == current

    def test_update_unknown_issue_is_not_found(self, saved_data):
        """명세: 없는 이슈는 NOT_FOUND이고 데이터를 바꾸지 않는다."""
        before = saved_data()

        assert_failure(update_issue_status("ISSUE-999", "IN_PROGRESS"), "NOT_FOUND")
        assert saved_data() == before

    def test_update_to_same_status_succeeds_without_change(self, saved_data):
        """명세(초안): 같은 상태 요청은 성공하고 아무것도 바꾸지 않는다."""
        before = saved_data()

        result = update_issue_status("ISSUE-002", "IN_PROGRESS")

        assert result["ok"] is True
        assert result["data"]["previous_status"] == "IN_PROGRESS"
        assert result["data"]["new_status"] == "IN_PROGRESS"
        assert saved_data() == before
