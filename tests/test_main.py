"""main.py 실행 루프 테스트 (더미 모델).

S1-5 체크리스트의 "python main.py에서 세 기능을 각각 요청해 확인했다. 변경 요청 한 건은
한 번만 저장된다."를 API 없이 확인한다. build_agent가 ScriptedModel을 쓰도록 바꾸고,
input()에 요청 줄을 차례로 넣는다.

- 요청마다 최종 답변을 출력하고, 빈 줄에서 종료한다.
- 요청은 서로 독립이다. 이전 대화가 다음 요청의 모델 입력에 들어가지 않는다.
- 조회·등록·상태 변경 세 기능이 main 루프를 거쳐 동작하고, 변경 요청 한 건은 한 번만 저장된다.
- 반복 상한에 도달하면 안내 문구를 출력하고 다음 요청을 계속 받는다.
- OPENAI_API_KEY가 없으면 시작하지 않는다.

실행 방법: uv run pytest tests/test_main.py
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import agent
import main
import tools
from test_agent import ScriptedModel, calling, tool_call


@pytest.fixture
def run_main(monkeypatch, capsys):
    """요청 줄과 모델 응답을 받아 main()을 실행하고 출력(줄 목록)을 돌려준다."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def run(lines, responses):
        model = ScriptedModel(messages=iter(responses))
        monkeypatch.setattr(main, "build_agent", lambda: agent.build_agent(model))
        feed = iter([*lines, ""])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(feed))
        main.main()
        return model, capsys.readouterr().out.splitlines()

    return run


@pytest.fixture
def save_count(monkeypatch):
    """tools가 저장한 횟수를 센다."""
    calls = []
    original = tools.save_data

    def counting(data):
        calls.append(data)
        original(data)

    monkeypatch.setattr(tools, "save_data", counting)
    return lambda: len(calls)


def test_prints_answer_for_each_request_and_stops_on_blank_line(run_main):
    model, out = run_main(
        ["첫 요청", "두 번째 요청"],
        [AIMessage(content="첫 답변"), AIMessage(content="두 번째 답변")],
    )

    assert out[0] == "한 줄씩 독립 요청으로 실행합니다. 종료하려면 빈 줄을 입력하세요."
    assert out[1:] == ["첫 답변", "두 번째 답변"]
    assert len(model.inputs) == 2


def test_requests_are_independent(run_main):
    """이전 요청과 답변은 다음 요청의 모델 입력에 들어가지 않는다."""
    model, _ = run_main(
        ["첫 요청", "두 번째 요청"],
        [AIMessage(content="첫 답변"), AIMessage(content="두 번째 답변")],
    )

    second_input = model.inputs[1]
    humans = [m.content for m in second_input if isinstance(m, HumanMessage)]
    assert humans == ["두 번째 요청"]
    assert not any(isinstance(m, AIMessage) for m in second_input)


def test_three_features_through_main_loop(run_main, saved_data, save_count):
    """조회·등록·상태 변경을 각각 요청한다. 변경 요청 한 건당 저장은 한 번이다."""
    _, out = run_main(
        [
            "PROJ-001에서 진행 중인 이슈 보여줘",
            "PROJ-001에 '오류 메시지 수정' 이슈를 HIGH로 등록해줘",
            "ISSUE-001을 IN_PROGRESS로 바꿔줘",
        ],
        [
            calling(tool_call("list_issues", "call-1", project_id="PROJ-001", status="IN_PROGRESS")),
            AIMessage(content="진행 중인 이슈는 ISSUE-002입니다."),
            calling(tool_call("create_issue", "call-2", project_id="PROJ-001",
                              title="오류 메시지 수정", priority="HIGH")),
            AIMessage(content="ISSUE-004를 등록했습니다."),
            calling(tool_call("update_issue_status", "call-3",
                              issue_id="ISSUE-001", new_status="IN_PROGRESS")),
            AIMessage(content="ISSUE-001을 IN_PROGRESS로 변경했습니다."),
        ],
    )

    assert out[1:] == [
        "진행 중인 이슈는 ISSUE-002입니다.",
        "ISSUE-004를 등록했습니다.",
        "ISSUE-001을 IN_PROGRESS로 변경했습니다.",
    ]
    assert save_count() == 2  # 조회 0번 + 등록 1번 + 상태 변경 1번
    issues = {i["id"]: i for i in saved_data()["issues"]}
    assert len(issues) == 4
    assert issues["ISSUE-004"]["status"] == "TODO"
    assert issues["ISSUE-001"]["status"] == "IN_PROGRESS"


def test_failed_change_request_saves_nothing(run_main, save_count, issue_status):
    """실패한 변경 요청은 저장하지 않는다."""
    run_main(
        ["ISSUE-001을 DONE으로 바꿔줘"],
        [
            calling(tool_call("update_issue_status", issue_id="ISSUE-001", new_status="DONE")),
            AIMessage(content="TODO에서 DONE으로 바로 변경할 수 없습니다."),
        ],
    )

    assert save_count() == 0
    assert issue_status("ISSUE-001") == "TODO"


def test_recursion_limit_prints_notice_and_continues(run_main):
    """반복 상한에 도달하면 안내를 출력하고, 다음 요청을 계속 처리한다."""
    # 첫 요청은 도구 호출만 6번 이어져 model·tools 12단계를 채우고, 13번째 단계에서 상한에 걸린다.
    # 남은 응답("다음 답변")은 두 번째 요청이 받는다.
    responses = [
        *(calling(tool_call("list_issues", f"call-{n}", project_id="PROJ-001")) for n in range(6)),
        AIMessage(content="다음 답변"),
    ]

    _, out = run_main(["반복 요청", "다음 요청"], responses)

    assert out[1:] == [
        "실행 반복 상한에 도달했습니다. 요청과 저장 상태를 확인하세요.",
        "다음 답변",
    ]


def test_missing_api_key_stops_before_start(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        main.main()
