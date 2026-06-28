"""Step 5: ReAct 에이전트 루프 — 도구를 끝날 때까지 반복 호출하다 종료한다.

핵심: agent <-> tools 순환(cyclic graph) + 직접 만든 종료 조건(should_continue).
- LLM이 더 이상 도구를 안 부르면 종료
- 또는 반복 한도(MAX_STEPS)에 도달하면 강제 종료 (무한루프 방지)
이것이 LangGraph로 만드는 '진짜 에이전트'.
"""

from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage

from llm import get_llm, configure_from_cli, log_messages
from tools import calculator, write_note, read_note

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
