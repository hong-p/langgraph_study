from pathlib import Path

import pytest

import tools


def test_calculator_basic():
    assert tools.calculator.invoke({"expression": "3 * 7"}) == "21"


def test_calculator_rejects_unsafe():
    result = tools.calculator.invoke({"expression": "__import__('os')"})
    assert "오류" in result


def test_write_then_read_note(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "NOTES_DIR", tmp_path)
    tools.write_note.invoke({"filename": "memo.txt", "content": "hello"})
    assert tools.read_note.invoke({"filename": "memo.txt"}) == "hello"


def test_read_missing_note_is_friendly(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "NOTES_DIR", tmp_path)
    result = tools.read_note.invoke({"filename": "nope.txt"})
    assert "없" in result


def test_path_escape_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "NOTES_DIR", tmp_path)
    result = tools.write_note.invoke(
        {"filename": "../escape.txt", "content": "x"}
    )
    assert "허용" in result or "오류" in result
    assert not (tmp_path.parent / "escape.txt").exists()
