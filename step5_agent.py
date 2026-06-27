"""Step 5: ReAct 에이전트 루프 — 도구 3개를 끝날 때까지 반복 호출한다.

핵심: agent <-> tools 순환(cyclic graph). tool_calls 있으면 tools로,
없으면 END. 이것이 LangGraph로 만드는 '진짜 에이전트'.
"""

from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage

from llm import get_llm
from tools import calculator, write_note, read_note

TOOLS = [calculator, write_note, read_note]


class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent(state: State) -> dict:
    llm = get_llm().bind_tools(TOOLS)
    return {"messages": [llm.invoke(state["messages"])]}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    # tools_condition: 마지막 메시지에 tool_calls 있으면 "tools", 없으면 END
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")  # 도구 결과를 다시 LLM으로 -> 루프
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    question = (
        "3 곱하기 7을 계산해서 result.txt 파일에 저장하고, "
        "그 파일을 다시 읽어서 내용을 알려줘."
    )
    result = app.invoke({"messages": [HumanMessage(content=question)]})
    # 전체 메시지 흐름 출력 (도구 호출 과정 시연용)
    for m in result["messages"]:
        m.pretty_print()
