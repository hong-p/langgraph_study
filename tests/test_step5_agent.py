from datetime import date, timedelta
from types import SimpleNamespace

from langgraph.graph import END

import step5_agent as s5


def test_days_since_counts_days():
    past = (date.today() - timedelta(days=10)).strftime("%Y-%m-%d")
    assert s5.days_since.invoke({"date_str": past}) == "10"


def test_days_since_invalid_format():
    assert "오류" in s5.days_since.invoke({"date_str": "2024"})


def test_write_then_read_note(tmp_path, monkeypatch):
    monkeypatch.setattr(s5, "NOTES_DIR", tmp_path)
    s5.write_note.invoke({"filename": "memo.txt", "content": "hello"})
    assert s5.read_note.invoke({"filename": "memo.txt"}) == "hello"


def test_append_note_adds_on_new_line(tmp_path, monkeypatch):
    # LLM이 \n을 안 붙여도 도구가 새 줄로 덧붙여야 한다
    monkeypatch.setattr(s5, "NOTES_DIR", tmp_path)
    s5.write_note.invoke({"filename": "a.txt", "content": "x"})
    s5.append_note.invoke({"filename": "a.txt", "content": "y"})
    assert s5.read_note.invoke({"filename": "a.txt"}) == "x\ny"


def test_read_missing_note_is_friendly(tmp_path, monkeypatch):
    monkeypatch.setattr(s5, "NOTES_DIR", tmp_path)
    assert "없" in s5.read_note.invoke({"filename": "nope.txt"})


def test_path_escape_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(s5, "NOTES_DIR", tmp_path)
    result = s5.write_note.invoke({"filename": "../escape.txt", "content": "x"})
    assert "허용" in result or "오류" in result
    assert not (tmp_path.parent / "escape.txt").exists()


def _msg(tool_calls):
    return SimpleNamespace(tool_calls=tool_calls)


def test_continue_when_tool_calls_and_under_limit():
    state = {"messages": [_msg([{"name": "days_since"}])], "steps": 1}
    assert s5.should_continue(state) == "tools"


def test_end_when_no_tool_calls():
    state = {"messages": [_msg([])], "steps": 1}
    assert s5.should_continue(state) == END


def test_end_when_step_limit_reached():
    state = {"messages": [_msg([{"name": "days_since"}])], "steps": s5.MAX_STEPS}
    assert s5.should_continue(state) == END
