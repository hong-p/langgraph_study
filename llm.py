"""공용 LLM 생성 모듈.

LLM 설정은 세 가지 우선순위로 정해진다 (앞쪽이 우선):
1. get_llm(...) 에 직접 넘긴 파라미터
2. configure(...) 로 등록한 값 (보통 CLI 인자에서 전달)
3. 환경변수 / .env (fallback)

profile 두 가지:
- test:     OpenAI gpt-4o-mini
- endpoint: 회사 사내 Qwen (OpenAI 호환 엔드포인트)

두 경우 모두 langchain-openai 의 ChatOpenAI 를 사용한다.
"""

import argparse
import os
import sys

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# configure() 로 등록되는 런타임 설정 (CLI 인자 등). None 값은 저장하지 않는다.
_CONFIG: dict = {}


def configure(*, profile=None, model=None, api_key=None, base_url=None) -> None:
    """LLM 파라미터를 런타임 기본값으로 등록한다. None 인자는 무시."""
    for key, value in {
        "profile": profile,
        "model": model,
        "api_key": api_key,
        "base_url": base_url,
    }.items():
        if value is not None:
            _CONFIG[key] = value


def _require(name: str, value, env_var: str) -> str:
    """파라미터/설정 값이 없으면 환경변수에서 읽고, 그래도 없으면 종료한다."""
    resolved = value or _CONFIG.get(name) or os.getenv(env_var)
    if not resolved:
        sys.exit(
            f"[설정 오류] {name} 값이 필요합니다.\n"
            f"CLI 인자(--{name.replace('_', '-')})로 넘기거나 "
            f"환경변수 {env_var}({'.env'})를 설정하세요."
        )
    return resolved


def get_llm(
    temperature: float = 0.0,
    *,
    profile: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> ChatOpenAI:
    """ChatOpenAI 인스턴스를 생성한다. 인자 > configure > 환경변수 순으로 적용."""
    profile = profile or _CONFIG.get("profile") or os.getenv("LLM_PROFILE", "test").strip()

    if profile == "test":
        return ChatOpenAI(
            model=model or _CONFIG.get("model") or os.getenv("TEST_MODEL", "gpt-4o-mini"),
            api_key=_require("api_key", api_key, "OPENAI_API_KEY"),
            temperature=temperature,
        )

    if profile == "endpoint":
        return ChatOpenAI(
            model=_require("model", model, "ENDPOINT_MODEL"),
            api_key=_require("api_key", api_key, "ENDPOINT_API_KEY"),
            base_url=_require("base_url", base_url, "ENDPOINT_BASE_URL"),
            temperature=temperature,
        )

    sys.exit(
        f"[설정 오류] 알 수 없는 profile={profile!r}. "
        f"'test' 또는 'endpoint' 중 하나여야 합니다."
    )


def log_messages(messages, tag: str = "LLM 요청") -> None:
    """LLM에 보내는 메시지(프롬프트)를 보기 좋게 로그로 출력한다.

    메시지 개수를 함께 찍어 누적되는 모습을 보여주고,
    AI의 도구 호출 요청(tool_calls)은 비어있지 않게 풀어서 출력한다.
    """
    print(f"\n===== [{tag}] LLM 호출 직전, 메시지 {len(messages)}개 =====")
    for m in messages:
        role = type(m).__name__.replace("Message", "") or "Msg"
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:  # 도구 호출 요청 메시지 (content가 비어있음)
            calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in tool_calls)
            print(f"[{role}] 🔧 도구 호출 요청 -> {calls}")
        else:
            print(f"[{role}] {getattr(m, 'content', '')}")
    print("=" * 40)


def add_llm_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """step 스크립트가 공통으로 받는 LLM CLI 인자를 등록한다."""
    g = parser.add_argument_group("LLM 설정 (없으면 .env 사용)")
    g.add_argument("--profile", choices=["test", "endpoint"], help="test=OpenAI, endpoint=회사 Qwen")
    g.add_argument("--model", help="모델 이름 (예: gpt-4o-mini)")
    g.add_argument("--api-key", help="API 키")
    g.add_argument("--base-url", help="OpenAI 호환 엔드포인트 (endpoint 프로파일)")
    return parser


def configure_from_cli() -> argparse.Namespace:
    """CLI 인자를 파싱해 configure()에 등록하고 Namespace를 돌려준다."""
    parser = argparse.ArgumentParser()
    add_llm_args(parser)
    args = parser.parse_args()
    configure(
        profile=args.profile,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
    )
    return args
