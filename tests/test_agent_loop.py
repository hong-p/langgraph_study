from types import SimpleNamespace

from langgraph.graph import END

import step5_agent as s5


def _msg(tool_calls):
    """tool_calls 속성만 가진 가짜 메시지."""
    return SimpleNamespace(tool_calls=tool_calls)


def test_continue_when_tool_calls_and_under_limit():
    state = {"messages": [_msg([{"name": "calculator"}])], "steps": 1}
    assert s5.should_continue(state) == "tools"


def test_end_when_no_tool_calls():
    state = {"messages": [_msg([])], "steps": 1}
    assert s5.should_continue(state) == END


def test_end_when_step_limit_reached():
    # tool_calls가 남아 있어도 한도 도달이면 강제 종료
    state = {"messages": [_msg([{"name": "calculator"}])], "steps": s5.MAX_STEPS}
    assert s5.should_continue(state) == END
