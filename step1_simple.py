"""Step 1: LangGraph 최소형 — 노드 1개로 LLM을 호출한다.

핵심: StateGraph 정의 -> 노드 추가 -> 엣지 연결 -> compile -> invoke
"""

from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage

from llm import get_llm, configure_from_cli, log_messages


class State(TypedDict):
    # add_messages: 메시지를 덮어쓰지 않고 누적하는 리듀서
    messages: Annotated[list, add_messages]


def call_llm(state: State) -> dict:
    """현재까지의 메시지로 LLM을 호출하고, 응답을 messages에 추가한다."""
    log_messages(state["messages"])  # LLM에 보내는 프롬프트 로그
    llm = get_llm()
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("call_llm", call_llm)
    graph.add_edge(START, "call_llm")
    graph.add_edge("call_llm", END)
    return graph.compile()


if __name__ == "__main__":
    configure_from_cli()  # --profile/--model/--api-key/--base-url (없으면 .env)
    app = build_graph()
    result = app.invoke(
        {"messages": [HumanMessage(content="LangGraph가 뭔지 한 문장으로 설명해줘.")]}
    )
    print(result["messages"][-1].content)
