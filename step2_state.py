"""Step 2: 노드 간 State 전달 — 요약 노드 -> 번역 노드.

핵심: 앞 노드가 State에 쓴 값을 뒷 노드가 읽어 이어서 처리한다.
"""

from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage

from llm import get_llm, configure_from_cli, log_messages


class State(TypedDict):
    text: str        # 입력 원문
    summary: str     # summarize 노드가 채움
    translated: str  # translate 노드가 채움


def summarize(state: State) -> dict:
    """원문을 한 문장으로 요약해 summary에 저장한다."""
    llm = get_llm()
    prompt = f"다음 글을 한국어 한 문장으로 요약해줘:\n\n{state['text']}"
    messages = [HumanMessage(content=prompt)]
    log_messages(messages, tag="summarize 요청")  # 프롬프트 로그
    resp = llm.invoke(messages)
    return {"summary": resp.content}


def translate(state: State) -> dict:
    """summary(앞 노드 결과)를 영어로 번역해 translated에 저장한다."""
    llm = get_llm()
    prompt = f"다음 한국어 문장을 영어로 번역해줘:\n\n{state['summary']}"
    messages = [HumanMessage(content=prompt)]
    log_messages(messages, tag="translate 요청")  # 프롬프트 로그
    resp = llm.invoke(messages)
    return {"translated": resp.content}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("summarize", summarize)
    graph.add_node("translate", translate)
    graph.add_edge(START, "summarize")
    graph.add_edge("summarize", "translate")
    graph.add_edge("translate", END)
    return graph.compile()


if __name__ == "__main__":
    configure_from_cli()  # --profile/--model/--api-key/--base-url (없으면 .env)
    app = build_graph()
    sample = (
        "LangGraph는 상태(State)를 공유하는 노드들의 그래프로 LLM 워크플로를 "
        "구성하는 라이브러리다. 분기와 반복(순환)을 표현할 수 있어 에이전트 구현에 적합하다."
    )
    result = app.invoke({"text": sample, "summary": "", "translated": ""})
    print("요약:", result["summary"])
    print("번역:", result["translated"])
