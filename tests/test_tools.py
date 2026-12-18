"""도구 함수 테스트.

conftest.py의 isolated_data fixture가 테스트마다 초기 데이터를 준비한다.
- 초기 이슈: ISSUE-001(TODO, HIGH), ISSUE-002(IN_PROGRESS, MEDIUM), ISSUE-003(DONE, LOW)
- saved_data(): 지금 저장된 데이터 전체
- issue_status(issue_id): 저장된 이슈 상태
"""

from tools import create_issue, list_issues, update_issue_status


# ---------------------------------------------------------------------------
# list_issues
# ---------------------------------------------------------------------------


def test_list_all_issues_of_project():
    """D-N1: 상태를 생략하면 프로젝트의 이슈를 모두 반환한다."""
    result = list_issues("PROJ-001")

    assert result["ok"] is True
    ids = [issue["id"] for issue in result["data"]["issues"]]
    assert ids == ["ISSUE-001", "ISSUE-002", "ISSUE-003"]


# ---------------------------------------------------------------------------
# create_issue
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# update_issue_status
# ---------------------------------------------------------------------------
