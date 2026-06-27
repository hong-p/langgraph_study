# LangGraph 단계별 학습 예제 (로컬 Qwen LLM) — 설계 문서

작성일: 2026-06-27

## 1. 목표

LangGraph의 핵심 개념을 **5단계로 점진적으로** 보여주는, **실제 동작하는** 예제 코드를 작성한다.
단계가 올라갈수록 LangGraph를 "왜 쓰는지"가 드러나도록 구성한다.

- 학습 대상: LangGraph 기본 골격 → State 전달 → tool calling → 조건부 분기 → 에이전트 루프
- 작성은 지금 이 환경에서 하고, 실제 LLM 실행은 두 가지 옵션으로 지원한다.

## 2. 환경 및 제약

- 언어: Python 3.12
- LLM 연결: **OpenAI 호환 인터페이스** (`langchain-openai`의 `ChatOpenAI`)
- LLM은 환경변수 프로파일(`LLM_PROFILE`)로 두 가지 중 선택:
  - **test**: 지금 여기서 테스트. OpenAI **gpt-4o-mini** (저렴, tool calling 안정적)
  - **endpoint**: 회사 사내 **Qwen ~27~32B** OpenAI 호환 엔드포인트 (운영용)
- 비밀정보는 `.env`로 분리 (`.env.example` 제공). 이 환경에서는 코드만 작성하고, 실행은 키만 채우면 가능.
- 도구는 외부 네트워크/유료 API 의존이 없도록 로컬에서만 동작.

## 3. 프로젝트 구조

```
langgraph/
├── llm.py              # 공용: LLM_PROFILE 읽어 ChatOpenAI 생성
├── tools.py            # 공용: calculator, write_note, read_note
├── step1_simple.py     # 1노드: 단순 LLM 호출
├── step2_state.py      # 다중 노드 State 파이프라인 (요약 → 번역)
├── step3_tool.py       # 도구 1회 호출
├── step4_branch.py     # 조건부 분기 (conditional edges)
├── step5_agent.py      # ReAct 에이전트 루프 (cyclic graph)
├── notes/              # 파일 도구 작업 폴더 (경로 제한 대상)
├── requirements.txt
├── .env.example        # LLM_PROFILE 및 프로파일별 변수
├── README.md           # 단계별 설명 + 실행법 + 기대 출력
└── docs.html           # 코드 설명용 단일 HTML 학습 문서 (자체완결)
```

각 `stepN_*.py`는 `if __name__ == "__main__":`로 **단독 실행 가능**하다.

## 4. LLM 설정 (`llm.py`)

환경변수 `LLM_PROFILE`(`test` | `endpoint`)에 따라 `ChatOpenAI` 인스턴스를 생성한다.

```
# .env 예시
LLM_PROFILE=test            # test | endpoint

# test 프로파일 (gpt-4o-mini)
OPENAI_API_KEY=sk-...
TEST_MODEL=gpt-4o-mini

# endpoint 프로파일 (회사 Qwen)
ENDPOINT_BASE_URL=http://사내주소/v1
ENDPOINT_API_KEY=...
ENDPOINT_MODEL=qwen2.5-32b-instruct
```

- 두 프로파일 모두 `ChatOpenAI` 사용.
  - `test`: `base_url` 생략(OpenAI 기본 엔드포인트), `model=TEST_MODEL`, `api_key=OPENAI_API_KEY`.
  - `endpoint`: `base_url=ENDPOINT_BASE_URL`, `model=ENDPOINT_MODEL`, `api_key=ENDPOINT_API_KEY`.
- `get_llm()` 같은 헬퍼 하나를 노출해 각 step 파일이 동일하게 import.
- 선택된 프로파일에 필요한 환경변수가 없으면 **명확한 메시지로 종료**(어떤 변수가 빠졌는지 + `.env.example` 안내).
- 모델명/주소는 모두 환경변수라 시점·환경 따라 쉽게 교체 가능.

## 5. 공용 도구 (`tools.py`)

LangChain `@tool` 데코레이터로 정의. 외부 의존 없음.

- `calculator(expression: str) -> str` — 수식 계산. 안전한 평가(허용된 연산만).
- `write_note(filename: str, content: str) -> str` — `notes/` 폴더에 파일 저장.
- `read_note(filename: str) -> str` — `notes/` 폴더의 파일 읽기.

**파일 도구 안전장치**: 모든 경로는 `notes/` 디렉터리 안으로 강제(resolve 후 `notes/` 하위가 아니면 거부). `..` 등 디렉터리 탈출 차단. 없는 파일 읽기 시 예외 대신 친절한 에러 문자열 반환.

## 6. 단계별 내용

### step1_simple.py — LangGraph 최소형
- State: `{messages}` 1개.
- 노드 1개(`call_llm`): `START → call_llm → END`.
- 학습 포인트: `StateGraph` / 노드 / 엣지 / `compile` / `invoke` 기본 골격.

### step2_state.py — State로 노드 간 데이터 전달
- State: `{text, summary, translated}`.
- `summarize` 노드 → `translate` 노드. 앞 노드가 쓴 `summary`를 뒷 노드가 읽어 사용.
- 학습 포인트: 노드는 State 일부만 읽고/갱신하는 순차 파이프라인.

### step3_tool.py — 도구 1회 호출
- `calculator` 하나만 `bind_tools`.
- 흐름: LLM이 tool_call 생성 → 도구 실행 → `ToolMessage`로 결과 반환 → LLM이 최종 답변.
- 수동 2노드 구성으로 tool_call 흐름을 명확히 노출.
- 학습 포인트: `bind_tools`, `AIMessage.tool_calls`, `ToolMessage`.

### step4_branch.py — 조건부 분기
- 입력이 "계산이 필요한가?"에 따라 `add_conditional_edges`로 경로 분기(계산 경로 vs 바로 답변 경로).
- 학습 포인트: State를 보고 다음 노드를 정하는 라우터 함수.

### step5_agent.py — ReAct 에이전트 루프 (핵심)
- 도구 3개(`calculator`, `write_note`, `read_note`) 바인딩.
- `agent` 노드 ↔ `tools` 노드 순환: tool_call 있으면 `tools`로, 없으면 `END` (`tools_condition` 패턴).
- 데모 질문: *"3 곱하기 7 계산해서 result.txt에 저장하고, 그 파일 다시 읽어서 알려줘"*
  → calculator → write_note → read_note, 도구 3회 자동 호출.
- 학습 포인트: cyclic graph = "진짜 에이전트".

## 7. 에러 처리 (학습용, 가볍게)

- `llm.py`: 선택 프로파일의 필수 환경변수 누락 시 명확한 메시지로 종료.
- 파일 도구: 경로를 `notes/` 안으로 강제, 없는 파일은 친절한 에러 문자열 반환.
- 각 step 파일은 단독 실행 가능하며, 실행 전 환경변수 미설정 시 안내 메시지 출력.

## 8. 검증 방법

이 환경에서는 LLM을 실행할 수 없으므로:

- (a) 모든 파일이 임포트/문법 통과: `python -c "import step1_simple"` 등 또는 `py_compile`.
- (b) LLM이 필요 없는 로직(파일 도구 경로 제한, 라우터 함수, calculator)은 단위 동작 확인.

실제 LLM 실행 검증(회사 또는 키 입력 후):

- `.env`에 `LLM_PROFILE=test` + `OPENAI_API_KEY` 채우고 `python step1_simple.py` … `step5_agent.py` 순서대로 실행.
- README에 단계별 기대 출력 예시 기재.

## 9. 코드 설명 HTML 문서 (`docs.html`)

작성한 예제 코드를 설명하는 **단일 자체완결 HTML 문서**. 화면 공유하며 시연(demo)하기 좋은 **스크롤 문서형**.

- 위치: 프로젝트 루트 `docs.html`. 브라우저로 바로 열어 사용. **파일 하나만 보내면 공유 끝**.
- **외부 CDN/인터넷 의존 0** — 인라인 CSS/JS만 사용(사내망/오프라인에서도 열림). 코드는 `<pre><code>`로 표시.
- 언어: 한국어.
- 형식: **스크롤 문서형**(위→아래로 읽음).
  - 상단 고정/상단 배치 목차: 1~5단계 앵커 링크로 점프.
  - 단계별 섹션(1~5) 각각: 개념 설명 → 전체 코드 → 핵심 줄 설명 → 그래프 구조(텍스트/간단 도식) → 실행법.
- 시연 지원 기능:
  - **코드 복사 버튼**: 각 코드 블록 우상단 버튼으로 클립보드 복사 → 시연 중 터미널에 바로 붙여넣어 실행. (인라인 JS, 의존성 없음)
  - **기대 출력 박스**: 각 단계의 실행 기대 결과를 별도 박스로 표시 → LLM 못 돌리는 자리에서도 결과 설명 가능.
- 정적 HTML이므로 브라우저 안에서 파이썬을 실행하지는 않는다. 시연은 "HTML은 화면 공유로 설명 + 코드는 터미널에서 실행" 형태.
- 코드 변경 시 문서도 함께 갱신(코드가 진실의 원천). 작성은 코드 완성 후 마지막에 진행.

## 10. 의존성 (`requirements.txt`)

- `langgraph`
- `langchain-openai`
- `python-dotenv`

## 11. 범위 밖 (YAGNI)

- 메모리/체크포인터(6단계), human-in-the-loop, 스트리밍, 멀티 에이전트, 웹 UI는 이번 범위에 포함하지 않는다.
- 실제 외부 API 연동 도구(실날씨/검색 등)는 포함하지 않는다.
