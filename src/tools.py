import threading
from functools import wraps

from storage import load_data, save_data

STATUSES = ("TODO", "IN_PROGRESS", "DONE")
TRANSITIONS = {("TODO", "IN_PROGRESS"), ("IN_PROGRESS", "DONE")}

def success(**data):
    return {"ok": True, "data": data}


def failure(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


def find(records, record_id):
    return next((record for record in records if record["id"] == record_id), None)


def valid_text(value):
    return isinstance(value, str) and bool(value.strip())

def next_id(records, prefix):
    used = {record["id"] for record in records}
    number = 1
    while f"{prefix}-{number:03d}" in used:
        number += 1
    return f"{prefix}-{number:03d}"


# 변경 도구는 읽기 → 수정 → 쓰기를 한 단위로 실행한다.
# ToolNode는 한 응답의 tool_calls를 스레드로 동시에 실행하므로, 잠금이 없으면
# 두 호출이 같은 원본을 읽고 나중에 쓴 쪽이 먼저 쓴 변경을 덮어쓴다.
_write_lock = threading.Lock()


def serialized(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with _write_lock:
            return fn(*args, **kwargs)
    return wrapper


def list_issues(project_id: str, status: str | None = None) -> dict:
    """프로젝트의 이슈 목록을 조회하며 상태를 선택해 필터링할 수 있다."""
    
    data = load_data()

    if not find(data["projects"], project_id):
        return failure("NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    if status is not None and status not in STATUSES:
        return failure("INVALID_INPUT", f"상태는 {', '.join(STATUSES)} 중 하나여야 합니다.")
    issues = [issue for issue in data["issues"] if issue["project_id"] == project_id]
    if status is not None:
        issues = [issue for issue in issues if issue["status"] == status]
    
    return success(issues=issues)


@serialized
def create_issue(project_id: str, title: str, priority: str) -> dict:
    """프로젝트에 TODO 이슈를 등록한다. 우선순위는 LOW, MEDIUM, HIGH다."""
    
    data = load_data()
    
    if not find(data["projects"], project_id):
        return failure("NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    if not valid_text(title):
        return failure("INVALID_INPUT", "제목은 비어 있을 수 없습니다.")
    if priority not in ("LOW", "MEDIUM", "HIGH"):
        return failure("INVALID_INPUT", "우선순위는 LOW, MEDIUM, HIGH 중 하나여야 합니다.")
    
    issue = {"id": next_id(data["issues"], "ISSUE"), "project_id": project_id, "title": title, "priority": priority, "status": "TODO"}
    data["issues"].append(issue)

    save_data(data)

    return success(issue=issue)


@serialized
def update_issue_status(issue_id: str, new_status: str) -> dict:
    """이슈 상태를 TODO에서 IN_PROGRESS, IN_PROGRESS에서 DONE으로 진행한다."""
    
    data = load_data()
    issue = find(data["issues"], issue_id)
    
    if not issue:
        return failure("NOT_FOUND", "이슈를 찾을 수 없습니다.")
    if new_status not in STATUSES:
        return failure("INVALID_INPUT", f"상태는 {', '.join(STATUSES)} 중 하나여야 합니다.")

    previous_status = issue["status"]
    result = success(issue_id=issue_id, previous_status=previous_status, new_status=new_status)
    if previous_status == new_status:
        return result  # 같은 상태: 성공, 저장하지 않음
    if (previous_status, new_status) not in TRANSITIONS:
        return failure("INVALID_TRANSITION",
                       f"{previous_status}에서 {new_status}로 변경할 수 없습니다.")

    issue["status"] = new_status
    
    save_data(data)
    
    return result


DOMAIN_TOOLS = (list_issues, create_issue, update_issue_status)
