# LangGraph 단계별 학습 예제 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LangGraph 핵심 개념을 5단계로 보여주는 실제 동작 예제 코드와, 시연용 단일 HTML 문서를 만든다.

**Architecture:** 공용 `llm.py`(OpenAI 호환 `ChatOpenAI`, `LLM_PROFILE`로 test=gpt-4o-mini / endpoint=회사 Qwen 전환)와 공용 `tools.py`(calculator, write_note, read_note) 위에, 단계별 독립 실행 파일 `step1`~`step5`를 쌓는다. LLM 비의존 로직(calculator, 파일도구 경로제한, 라우터)은 pytest로 검증하고, LLM 의존 부분은 import/compile + 문서화된 기대 출력으로 검증한다. 마지막에 코드 설명용 `docs.html`(스크롤 문서형, 자체완결)을 작성한다.

**Tech Stack:** Python 3.12, langgraph, langchain-openai, python-dotenv, pytest

---

## File Structure

- `requirements.txt` — 의존성
- `.env.example` — `LLM_PROFILE` 및 프로파일별 환경변수 템플릿
- `.gitignore` — `.env`, `__pycache__`, `notes/*` 제외
- `llm.py` — `get_llm()`: 환경변수 읽어 `ChatOpenAI` 생성
- `tools.py` — `calculator`, `write_note`, `read_note` (`@tool`), `notes/` 경로 제한 헬퍼
- `step1_simple.py` — 1노드 단순 LLM 호출
- `step2_state.py` — 다중 노드 State 파이프라인 (요약 → 번역)
- `step3_tool.py` — 도구 1회 호출 (calculator)
- `step4_branch.py` — 조건부 분기 (라우터 함수 + conditional edges)
- `step5_agent.py` — ReAct 에이전트 루프 (도구 3개, cyclic)
- `tests/test_tools.py` — calculator, 파일도구 경로제한 테스트
- `tests/test_router.py` — step4 라우터 함수 테스트
- `README.md` — 단계별 설명 + 실행법 + 기대 출력
- `docs.html` — 코드 설명용 단일 HTML (스크롤 문서형, 코드 복사 버튼, 기대 출력 박스)
- `notes/.gitkeep` — 파일 도구 작업 폴더 유지

---

## Task 1: 프로젝트 스캐폴딩 & git 초기화

**Files:**
- Create: `requirements.txt`, `.env.example`, `.gitignore`, `notes/.gitkeep`

- [ ] **Step 1: git 저장소 초기화**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && git init
```
Expected: "Initialized empty Git repository ..." (이미 spec/plan 문서가 있으므로 이후 add 가능)

- [ ] **Step 2: `requirements.txt` 작성**

```
langgraph
langchain-openai
python-dotenv
pytest
```

- [ ] **Step 3: `.env.example` 작성**

```
# 사용할 프로파일 선택: test | endpoint
LLM_PROFILE=test

# --- test 프로파일 (여기서 바로 테스트, OpenAI gpt-4o-mini) ---
OPENAI_API_KEY=sk-여기에키
TEST_MODEL=gpt-4o-mini

# --- endpoint 프로파일 (회사 사내 Qwen, OpenAI 호환 엔드포인트) ---
ENDPOINT_BASE_URL=http://사내주소:포트/v1
ENDPOINT_API_KEY=dummy-or-real
ENDPOINT_MODEL=qwen2.5-32b-instruct
```

- [ ] **Step 4: `.gitignore` 작성**

```
.env
__pycache__/
*.pyc
.venv/
venv/
notes/*
!notes/.gitkeep
```

- [ ] **Step 5: `notes/.gitkeep` 생성 (빈 파일)**

빈 파일로 생성하여 `notes/` 폴더를 git에 유지.

- [ ] **Step 6: 의존성 설치 확인 (선택, 네트워크 가능 시)**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m pip install -r requirements.txt
```
Expected: 설치 성공. (네트워크 불가 시 이 단계는 건너뛰고 회사에서 수행 — README에 기재)

- [ ] **Step 7: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add requirements.txt .env.example .gitignore notes/.gitkeep docs/
git commit -m "chore: 프로젝트 스캐폴딩 및 의존성 정의

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: 공용 LLM 설정 (`llm.py`)

**Files:**
- Create: `llm.py`

- [ ] **Step 1: `llm.py` 작성**

```python
"""공용 LLM 생성 모듈.

LLM_PROFILE 환경변수로 두 가지 LLM을 전환한다.
- test:     OpenAI gpt-4o-mini (지금 여기서 테스트용)
- endpoint: 회사 사내 Qwen (OpenAI 호환 엔드포인트)

두 경우 모두 langchain-openai 의 ChatOpenAI 를 사용한다.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def _require(var: str) -> str:
    """필수 환경변수를 읽고, 없으면 안내 메시지와 함께 종료한다."""
    value = os.getenv(var)
    if not value:
        sys.exit(
            f"[설정 오류] 환경변수 {var} 가 필요합니다.\n"
            f".env.example 를 참고해 .env 파일을 채워주세요."
        )
    return value


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    """LLM_PROFILE 에 따라 ChatOpenAI 인스턴스를 생성한다."""
    profile = os.getenv("LLM_PROFILE", "test").strip()

    if profile == "test":
        return ChatOpenAI(
            model=os.getenv("TEST_MODEL", "gpt-4o-mini"),
            api_key=_require("OPENAI_API_KEY"),
            temperature=temperature,
        )

    if profile == "endpoint":
        return ChatOpenAI(
            model=_require("ENDPOINT_MODEL"),
            api_key=_require("ENDPOINT_API_KEY"),
            base_url=_require("ENDPOINT_BASE_URL"),
            temperature=temperature,
        )

    sys.exit(
        f"[설정 오류] 알 수 없는 LLM_PROFILE={profile!r}. "
        f"'test' 또는 'endpoint' 중 하나여야 합니다."
    )
```

- [ ] **Step 2: 임포트/문법 검증**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -c "import llm; print('ok')"
```
Expected: `ok` 출력 (langchain-openai 미설치 시 ImportError — 설치 후 재시도. 네트워크 불가면 `python3 -m py_compile llm.py` 로 문법만 확인)

- [ ] **Step 3: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add llm.py
git commit -m "feat: LLM_PROFILE 기반 공용 LLM 설정 추가

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: 공용 도구 (`tools.py`) — TDD

**Files:**
- Create: `tools.py`, `tests/test_tools.py`

- [ ] **Step 1: 실패하는 테스트 작성 (`tests/test_tools.py`)**

```python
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
```

- [ ] **Step 2: 테스트 실패 확인**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m pytest tests/test_tools.py -v
```
Expected: FAIL ("No module named 'tools'" 또는 attribute 없음)

- [ ] **Step 3: `tools.py` 구현**

```python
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
```

- [ ] **Step 4: 테스트 통과 확인**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m pytest tests/test_tools.py -v
```
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add tools.py tests/test_tools.py
git commit -m "feat: 공용 도구(calculator, 파일 메모) 추가 + 테스트

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: Step1 — 단순 LLM 호출 (`step1_simple.py`)

**Files:**
- Create: `step1_simple.py`

- [ ] **Step 1: `step1_simple.py` 작성**

```python
"""Step 1: LangGraph 최소형 — 노드 1개로 LLM을 호출한다.

핵심: StateGraph 정의 -> 노드 추가 -> 엣지 연결 -> compile -> invoke
"""

from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage

from llm import get_llm


class State(TypedDict):
    # add_messages: 메시지를 덮어쓰지 않고 누적하는 리듀서
    messages: Annotated[list, add_messages]


def call_llm(state: State) -> dict:
    """현재까지의 메시지로 LLM을 호출하고, 응답을 messages에 추가한다."""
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
    app = build_graph()
    result = app.invoke(
        {"messages": [HumanMessage(content="LangGraph가 뭔지 한 문장으로 설명해줘.")]}
    )
    print(result["messages"][-1].content)
```

- [ ] **Step 2: 문법/임포트 검증**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m py_compile step1_simple.py && echo compiled
```
Expected: `compiled` (의존성 설치 + .env 채워졌다면 `python3 step1_simple.py` 로 실제 응답 확인 가능)

- [ ] **Step 3: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add step1_simple.py
git commit -m "feat: step1 단순 LLM 호출 그래프

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 5: Step2 — State 파이프라인 (`step2_state.py`)

**Files:**
- Create: `step2_state.py`

- [ ] **Step 1: `step2_state.py` 작성**

```python
"""Step 2: 노드 간 State 전달 — 요약 노드 -> 번역 노드.

핵심: 앞 노드가 State에 쓴 값을 뒷 노드가 읽어 이어서 처리한다.
"""

from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage

from llm import get_llm


class State(TypedDict):
    text: str        # 입력 원문
    summary: str     # summarize 노드가 채움
    translated: str  # translate 노드가 채움


def summarize(state: State) -> dict:
    """원문을 한 문장으로 요약해 summary에 저장한다."""
    llm = get_llm()
    prompt = f"다음 글을 한국어 한 문장으로 요약해줘:\n\n{state['text']}"
    resp = llm.invoke([HumanMessage(content=prompt)])
    return {"summary": resp.content}


def translate(state: State) -> dict:
    """summary(앞 노드 결과)를 영어로 번역해 translated에 저장한다."""
    llm = get_llm()
    prompt = f"다음 한국어 문장을 영어로 번역해줘:\n\n{state['summary']}"
    resp = llm.invoke([HumanMessage(content=prompt)])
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
    app = build_graph()
    sample = (
        "LangGraph는 상태(State)를 공유하는 노드들의 그래프로 LLM 워크플로를 "
        "구성하는 라이브러리다. 분기와 반복(순환)을 표현할 수 있어 에이전트 구현에 적합하다."
    )
    result = app.invoke({"text": sample, "summary": "", "translated": ""})
    print("요약:", result["summary"])
    print("번역:", result["translated"])
```

- [ ] **Step 2: 문법 검증**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m py_compile step2_state.py && echo compiled
```
Expected: `compiled`

- [ ] **Step 3: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add step2_state.py
git commit -m "feat: step2 State 파이프라인(요약->번역)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 6: Step3 — 도구 1회 호출 (`step3_tool.py`)

**Files:**
- Create: `step3_tool.py`

- [ ] **Step 1: `step3_tool.py` 작성**

```python
"""Step 3: tool calling — LLM이 calculator를 호출하고 결과를 이어받는다.

핵심: bind_tools -> AIMessage.tool_calls -> 도구 실행 -> ToolMessage -> 최종 답변
수동 2노드(agent, tools)로 흐름을 드러낸다.
"""

from typing import Annotated, TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, ToolMessage

from llm import get_llm
from tools import calculator

TOOLS = {"calculator": calculator}


class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent(state: State) -> dict:
    """도구가 바인딩된 LLM 호출."""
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
    app = build_graph()
    result = app.invoke(
        {"messages": [HumanMessage(content="123 곱하기 7은 얼마야?")]}
    )
    print(result["messages"][-1].content)
```

- [ ] **Step 2: 문법 검증**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m py_compile step3_tool.py && echo compiled
```
Expected: `compiled`

- [ ] **Step 3: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add step3_tool.py
git commit -m "feat: step3 tool calling (calculator)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 7: Step4 — 조건부 분기 (`step4_branch.py`) + 라우터 테스트

**Files:**
- Create: `step4_branch.py`, `tests/test_router.py`

- [ ] **Step 1: 라우터 실패 테스트 작성 (`tests/test_router.py`)**

라우터는 LLM 없이 순수 함수로 동작하므로 단위 테스트한다.

```python
import step4_branch as s4


def test_route_to_calc_when_digits_and_op():
    assert s4.needs_calc("3 + 4 알려줘") == "calc"


def test_route_to_answer_when_no_math():
    assert s4.needs_calc("오늘 기분이 어때?") == "answer"
```

- [ ] **Step 2: 테스트 실패 확인**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m pytest tests/test_router.py -v
```
Expected: FAIL ("module 'step4_branch' has no attribute 'needs_calc'" 또는 import 오류)

- [ ] **Step 3: `step4_branch.py` 구현**

```python
"""Step 4: 조건부 분기 — 입력에 계산이 필요한지 보고 경로를 나눈다.

핵심: add_conditional_edges + 순수 라우터 함수(needs_calc).
계산 경로는 calculator 도구를, 일반 경로는 LLM 답변을 사용한다.
"""

import re
from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage

from llm import get_llm
from tools import calculator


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
    resp = llm.invoke([HumanMessage(content=state["question"])])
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
    app = build_graph()
    for q in ["12 * 12 알려줘", "랭그래프 장점 한 가지만 말해줘"]:
        out = app.invoke({"question": q, "answer": ""})
        print(f"Q: {q}\nA: {out['answer']}\n")
```

- [ ] **Step 4: 테스트 통과 확인**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m pytest tests/test_router.py -v
```
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add step4_branch.py tests/test_router.py
git commit -m "feat: step4 조건부 분기 + 라우터 테스트

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 8: Step5 — ReAct 에이전트 루프 (`step5_agent.py`)

**Files:**
- Create: `step5_agent.py`

- [ ] **Step 1: `step5_agent.py` 작성**

```python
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
```

- [ ] **Step 2: 문법 검증**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m py_compile step5_agent.py && echo compiled
```
Expected: `compiled`

- [ ] **Step 3: 전체 테스트 회귀 확인**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -m pytest -v
```
Expected: 모든 테스트 통과 (test_tools 5 + test_router 2)

- [ ] **Step 4: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add step5_agent.py
git commit -m "feat: step5 ReAct 에이전트 루프 (도구 3개)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 9: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: `README.md` 작성**

````markdown
# LangGraph 단계별 학습 예제

LangGraph 핵심 개념을 5단계로 익히는 예제. 로컬/사내 Qwen 또는 OpenAI gpt-4o-mini로 동작.

## 준비

```bash
pip install -r requirements.txt
cp .env.example .env   # 그리고 .env 값 채우기
```

`.env`의 `LLM_PROFILE`로 LLM을 고른다:
- `test`     → OpenAI gpt-4o-mini (`OPENAI_API_KEY` 필요)
- `endpoint` → 회사 Qwen (`ENDPOINT_BASE_URL`, `ENDPOINT_API_KEY`, `ENDPOINT_MODEL` 필요)

## 실행

| 단계 | 파일 | 개념 | 실행 |
|------|------|------|------|
| 1 | `step1_simple.py` | 단순 LLM 호출 | `python step1_simple.py` |
| 2 | `step2_state.py` | 노드 간 State 전달 | `python step2_state.py` |
| 3 | `step3_tool.py` | tool calling | `python step3_tool.py` |
| 4 | `step4_branch.py` | 조건부 분기 | `python step4_branch.py` |
| 5 | `step5_agent.py` | ReAct 에이전트 루프 | `python step5_agent.py` |

### 기대 출력 (예시)

- step1: LangGraph를 한 문장으로 설명하는 답변.
- step2: `요약: ...` / `번역: ...` 두 줄.
- step3: `123 곱하기 7` → `861` 이 포함된 답변.
- step4: 계산 질문은 `계산 결과: 144`, 일반 질문은 LLM 답변.
- step5: calculator→write_note→read_note 도구가 차례로 호출되고, 마지막에 `result.txt` 내용(`21`)을 읽어 답변.

## 테스트

```bash
pytest -v
```
LLM이 필요 없는 로직(계산기, 파일 도구 경로 제한, 라우터)을 검증한다.

## 코드 설명 문서

`docs.html`을 브라우저로 열면 단계별 코드 설명을 볼 수 있다. (인터넷 불필요)
````

- [ ] **Step 2: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add README.md
git commit -m "docs: README 작성

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 10: 시연용 HTML 문서 (`docs.html`)

**Files:**
- Create: `docs.html`

- [ ] **Step 1: `docs.html` 작성 (스크롤 문서형, 자체완결)**

요구사항을 모두 만족하는 단일 HTML을 작성한다:
- `<head>`에 인라인 `<style>` (외부 CSS/폰트 CDN 금지). 가독성 좋은 라이트 테마, 본문 폭 제한, 코드 블록은 모노스페이스+옅은 배경+가로 스크롤.
- 상단에 제목 + 개요 + **목차**(각 단계 `#step1`~`#step5` 앵커 링크) + 준비(.env/requirements) 안내.
- 각 단계 섹션(`<section id="stepN">`) 구성:
  1. 제목과 개념 설명 (한두 문단)
  2. **전체 코드 블록** — 해당 `stepN_*.py` 내용을 그대로 `<pre><code>`에 넣음 (HTML 이스케이프: `<` `>` `&`)
  3. 핵심 줄 설명 (불릿)
  4. 그래프 구조 — 텍스트 도식 (예: `START → call_llm → END`, step5는 `agent ⇄ tools` 순환 표기)
  5. 실행법(`python stepN_*.py`)과 **기대 출력 박스**(`.expected` 클래스, README의 기대 출력과 동일 내용)
- 각 코드 블록 우상단에 **복사 버튼**: 인라인 `<script>`로 `navigator.clipboard.writeText` 사용. 외부 라이브러리 없음. 버튼 클릭 시 "복사됨" 잠깐 표시.
- 코드 블록 내용은 실제 작성된 `stepN_*.py` 파일과 **동일**해야 한다(작성 시 각 파일을 읽어 그대로 반영, 코드가 진실의 원천).

복사 버튼 스크립트 패턴(참고):

```html
<script>
document.querySelectorAll(".copy-btn").forEach(function (btn) {
  btn.addEventListener("click", function () {
    var code = btn.closest(".code-wrap").querySelector("code").innerText;
    navigator.clipboard.writeText(code).then(function () {
      var old = btn.textContent;
      btn.textContent = "복사됨";
      setTimeout(function () { btn.textContent = old; }, 1200);
    });
  });
});
</script>
```

코드 블록 마크업 패턴(참고):

```html
<div class="code-wrap">
  <button class="copy-btn">복사</button>
  <pre><code><!-- 이스케이프된 stepN 코드 --></code></pre>
</div>
```

- [ ] **Step 2: HTML 유효성 가볍게 확인**

Run:
```bash
cd /Users/hongp/dev/gg/langgraph && python3 -c "import pathlib,html.parser
class P(html.parser.HTMLParser):
    pass
P().feed(pathlib.Path('docs.html').read_text(encoding='utf-8'))
print('parsed ok')"
```
Expected: `parsed ok` (파싱 에러 없음). 이후 브라우저로 직접 열어 목차 점프·복사 버튼·기대 출력 박스 동작 육안 확인.

- [ ] **Step 3: 코드-문서 일치 확인**

`docs.html` 안의 각 step 코드 블록이 실제 `stepN_*.py`와 일치하는지 눈으로 대조(또는 핵심 함수명/시그니처 일치 확인).

- [ ] **Step 4: Commit**

```bash
cd /Users/hongp/dev/gg/langgraph
git add docs.html
git commit -m "docs: 시연용 코드 설명 HTML(docs.html) 추가

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## 완료 기준

- `pytest -v` 전부 통과 (LLM 비의존 로직).
- 모든 `step*.py`가 `py_compile` 통과.
- `.env`(test 프로파일, OPENAI_API_KEY) 채우면 step1~step5 실제 실행 가능.
- `docs.html`을 브라우저로 열어 목차 이동, 코드 복사, 기대 출력 확인 가능.
- 회사에서는 `.env`의 `LLM_PROFILE=endpoint` + 사내 Qwen 정보만 채우면 동일 코드로 동작.
