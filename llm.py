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
