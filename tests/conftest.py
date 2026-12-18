"""모든 테스트가 공유하는 fixture.

테스트마다 임시 폴더에 initial.json을 복사하고 storage가 그 폴더를 쓰게 한다.
실제 data/projects.json은 건드리지 않으며, 테스트는 항상 초기 데이터에서 시작한다.
"""

import shutil

import pytest

import storage


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    """storage의 데이터 경로를 테스트 전용 임시 폴더로 바꾼다."""
    initial_path = tmp_path / "initial.json"
    shutil.copy(storage.INITIAL_PATH, initial_path)

    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "INITIAL_PATH", initial_path)
    monkeypatch.setattr(storage, "PROJECTS_PATH", tmp_path / "projects.json")
    return tmp_path


@pytest.fixture
def saved_data():
    """지금 저장된 데이터를 읽는 함수. 도구 호출 전후의 저장 상태를 비교할 때 쓴다."""
    return storage.load_data


@pytest.fixture
def issue_status(saved_data):
    """이슈 ID로 저장된 상태를 읽는 함수."""

    def read(issue_id):
        issues = saved_data()["issues"]
        return next(issue["status"] for issue in issues if issue["id"] == issue_id)

    return read
