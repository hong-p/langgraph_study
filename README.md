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
