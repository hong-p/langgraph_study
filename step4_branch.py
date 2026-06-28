"""Step 4: 조건부 분기 — 입력에 계산이 필요한지 보고 경로를 나눈다.

핵심: add_conditional_edges + 순수 라우터 함수(needs_calc).
계산 경로는 calculator 도구를, 일반 경로는 LLM 답변을 사용한다.

도구는 이 단계에서 직접 들고 있는다(공용 모듈로 빼지 않음).
"""

import ast
import operator
import re
from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from llm import get_llm, configure_from_cli, log_messages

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


class State(TypedDict):
    question: str
    answer: str


def needs_calc(question: str) -> str:
    """숫자와 산술 연산자가 함께 있으면 'calc', 아니면 'answer'."""
    has_digit = bool(re.search(r"\d", question))
    has_op = bool(re.search(r"[+\-*/]", question))
    return "calc" if (has_digit and has_op) else "answer"


def route(state: State) -> str:
    return needs_calc(state["question"])


def calc_node(state: State) -> dict:
    """질문에서 산술식을 추출해 calculator로 계산한다."""
    expr = re.sub(r"[^0-9+\-*/.() ]", "", state["question"]).strip()
    result = calculator.invoke({"expression": expr})
    return {"answer": f"계산 결과: {result}"}


def answer_node(state: State) -> dict:
    """일반 질문은 LLM이 답한다."""
    llm = get_llm()
    messages = [HumanMessage(content=state["question"])]
    log_messages(messages)  # LLM에 보내는 프롬프트 로그
    resp = llm.invoke(messages)
    return {"answer": resp.content}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("calc", calc_node)
    graph.add_node("answer", answer_node)
    graph.add_conditional_edges(START, route, {"calc": "calc", "answer": "answer"})
    graph.add_edge("calc", END)
    graph.add_edge("answer", END)
    return graph.compile()


if __name__ == "__main__":
    configure_from_cli()  # --profile/--model/--api-key/--base-url (없으면 .env)
    app = build_graph()
    for q in ["12 * 12 알려줘", "랭그래프 장점 한 가지만 말해줘"]:
        out = app.invoke({"question": q, "answer": ""})
        print(f"Q: {q}\nA: {out['answer']}\n")
