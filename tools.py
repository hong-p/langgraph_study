"""공용 도구 모음. 외부 네트워크 의존 없음.

- calculator: 안전한 산술식 평가
- write_note / read_note: notes/ 폴더 안에서만 동작하는 파일 도구
"""

import ast
import operator
from pathlib import Path

from langchain_core.tools import tool

NOTES_DIR = Path(__file__).parent / "notes"

# 허용 연산자만 매핑 (안전한 계산기)
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("허용되지 않은 식")


@tool
def calculator(expression: str) -> str:
    """산술식을 계산한다. 예: '3 * 7'. + - * / ** % 만 지원."""
    try:
        result = _eval(ast.parse(expression, mode="eval").body)
        # 정수로 떨어지면 정수 문자열로
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return str(result)
    except Exception:
        return f"오류: '{expression}' 는 계산할 수 없습니다."


def _safe_path(filename: str) -> Path | None:
    """notes/ 안의 경로만 허용. 벗어나면 None."""
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    target = (NOTES_DIR / filename).resolve()
    if NOTES_DIR.resolve() not in target.parents and target != NOTES_DIR.resolve():
        return None
    return target


@tool
def write_note(filename: str, content: str) -> str:
    """메모를 notes/ 폴더의 파일에 저장한다."""
    target = _safe_path(filename)
    if target is None:
        return "오류: notes/ 폴더 밖 경로는 허용되지 않습니다."
    target.write_text(content, encoding="utf-8")
    return f"{filename} 저장 완료"


@tool
def read_note(filename: str) -> str:
    """notes/ 폴더에 저장된 메모를 읽는다."""
    target = _safe_path(filename)
    if target is None:
        return "오류: notes/ 폴더 밖 경로는 허용되지 않습니다."
    if not target.exists():
        return f"'{filename}' 파일이 없습니다."
    return target.read_text(encoding="utf-8")
