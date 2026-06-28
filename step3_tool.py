"""Step 3: tool calling — LLM이 도구를 호출하고 결과를 이어받는다.

핵심: bind_tools -> AIMessage.tool_calls -> 도구 실행 -> ToolMessage -> 최종 답변
수동 2노드(agent, tools)로 흐름을 드러낸다.

도구는 일부러 단순하게: 두 숫자를 더하지 않고 '문자처럼 이어 붙이는' concat_numbers.
(LLM이 스스로 계산하면 '5'라고 답하지만, 도구를 쓰면 '32'가 나온다
 -> 도구를 반드시 거쳐야 하는 깔끔한 tool calling 예시)
"""

from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from llm import get_llm, configure_from_cli, log_messages


@tool
def concat_numbers(a: int, b: int) -> str:
    """두 숫자를 더하지 않고 문자처럼 이어 붙인다. 예: 3, 2 -> "32"."""
    return str(a) + str(b)


TOOLS = {"concat_numbers": concat_numbers}


class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent(state: State) -> dict:
    """도구가 바인딩된 LLM 호출."""
    log_messages(state["messages"])  # LLM에 보내는 프롬프트 로그
    llm = get_llm().bind_tools(list(TOOLS.values()))
    return {"messages": [llm.invoke(state["messages"])]}


def run_tools(state: State) -> dict:
    """마지막 AIMessage의 tool_calls를 실행해 ToolMessage로 반환."""
    last = state["messages"][-1]
    outputs = []
    for call in last.tool_calls:
        result = TOOLS[call["name"]].invoke(call["args"])
        outputs.append(
            ToolMessage(content=str(result), tool_call_id=call["id"])
        )
    return {"messages": outputs}


def route(state: State) -> str:
    """tool_calls가 있으면 tools로, 없으면 종료."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


def build_graph():
    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # 도구 결과를 다시 LLM에 전달
    return graph.compile()


if __name__ == "__main__":
    configure_from_cli()  # --profile/--model/--api-key/--base-url (없으면 .env)
    app = build_graph()
    result = app.invoke(
        {"messages": [HumanMessage(content="3이랑 2를 합쳐줘.")]}
    )
    print(result["messages"][-1].content)
