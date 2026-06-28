"""Step 5: ReAct 에이전트 루프 — 도구를 끝날 때까지 반복 호출하다 종료한다.

핵심: agent <-> tools 순환(cyclic graph) + 직접 만든 종료 조건(should_continue).
- LLM이 더 이상 도구를 안 부르면 종료
- 또는 반복 한도(MAX_STEPS)에 도달하면 강제 종료 (무한루프 방지)
이것이 LangGraph로 만드는 '진짜 에이전트'.

도구(calculator, write_note, read_note)는 이 단계에서 직접 들고 있는다.
"""

import ast
import operator
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from llm import get_llm, configure_from_cli, log_messages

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


TOOLS = [calculator, write_note, read_note]
MAX_STEPS = 5  # agent 호출 최대 횟수 (안전 가드)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int  # agent 호출 횟수 (반복 한도 판단용)


def agent(state: State) -> dict:
    """도구가 바인딩된 LLM 호출 + 호출 횟수 증가."""
    log_messages(state["messages"])  # LLM에 보내는 프롬프트 로그
    llm = get_llm().bind_tools(TOOLS)
    return {
        "messages": [llm.invoke(state["messages"])],
        "steps": state.get("steps", 0) + 1,
    }


def should_continue(state: State) -> str:
    """순환을 이어갈지(tools) 종료할지(END) 결정하는 조건 함수."""
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return END  # LLM이 도구를 그만 부름 -> 종료
    if state["steps"] >= MAX_STEPS:
        return END  # 반복 한도 도달 -> 강제 종료
    return "tools"  # 도구 호출 남음 -> 계속 순환


def build_graph():
    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    # 순환 + 컨디셔널 조합: 조건에 따라 tools로 돌거나 END로 종료
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # 도구 결과를 다시 LLM으로 -> 루프
    return graph.compile()


if __name__ == "__main__":
    configure_from_cli()  # --profile/--model/--api-key/--base-url (없으면 .env)
    app = build_graph()
    question = (
        "3 곱하기 7을 계산해서 result.txt 파일에 저장하고, "
        "그 파일을 다시 읽어서 내용을 알려줘."
    )
    result = app.invoke({"messages": [HumanMessage(content=question)], "steps": 0})
    # 전체 메시지 흐름 출력 (도구 호출 과정 시연용)
    for m in result["messages"]:
        m.pretty_print()
    print(f"\n(총 agent 호출 {result['steps']}회)")
