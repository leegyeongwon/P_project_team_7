import asyncio
import json
import os
import time
from typing import Any, Optional, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from .config import LLM_FALLBACKS, LLM_MODEL

T = TypeVar("T", bound=BaseModel)

MAX_RETRIES = 2
MAX_INPUT_CHARS = 24000

_client: Optional[AsyncOpenAI] = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            base_url=os.environ["LITELLM_BASE_URL"],
            api_key=os.environ["LITELLM_MASTER_KEY"].strip().strip('"'),
            timeout=120,
        )
    return _client


def is_auth_error(e: Exception) -> bool:
    """API 키가 없거나 잘못된 경우(다른 모델로 넘어가면 해결될 수 있는 오류)."""
    msg = str(e)
    low = msg.lower()
    return (
        type(e).__name__ == "AuthenticationError"
        or "AuthenticationError" in msg
        or "API_KEY_INVALID" in msg
        or "invalid x-api-key" in low
        or "incorrect api key" in low
        or "api key not valid" in low
    )


def is_quota_error(e: Exception) -> bool:
    """크레딧 소진·일일 한도 초과처럼 다른 제공사 모델로 넘어가야 하는 오류."""
    low = str(e).lower()
    return any(k in low for k in ("insufficient_quota", "exceeded your current quota", "billing", "credit balance", "resource_exhausted", "quota"))


def is_billing_error(e: Exception) -> bool:
    """결제·크레딧 문제처럼 이 프로세스에서 다시 시도해도 소용없는 오류.

    Gemini의 분당·일일 한도 초과(429)도 "exceeded your current quota ... billing details"라는 문구를 쓰므로
    그 문구로는 판정하지 않는다 (한도는 시간이 지나면 풀림).
    """
    low = str(e).lower()
    return any(k in low for k in ("insufficient_quota", "credit balance", "no credits remaining"))


class _Unusable:
    """키 오류·크레딧 소진으로 잠시 건너뛸 모델. ttl초가 지나면 다시 시도한다.

    LiteLLM이 자체 폴백까지 실패하면 마지막 폴백 모델의 오류(예: 다른 제공사의 크레딧 소진)가
    요청한 모델의 오류로 돌아오므로, 영구히 빼지 않고 일정 시간만 뺀다.
    """

    def __init__(self, ttl: float = 600.0):
        self.ttl = ttl
        self._until: dict[str, float] = {}

    def add(self, model: str) -> None:
        self._until[model] = time.monotonic() + self.ttl

    def __contains__(self, model: object) -> bool:
        t = self._until.get(model)  # type: ignore[arg-type]
        if t is None:
            return False
        if time.monotonic() >= t:
            del self._until[model]  # type: ignore[arg-type]
            return False
        return True

    def clear(self) -> None:
        self._until.clear()


_unusable = _Unusable()


def candidate_models(first: Optional[str], fallbacks: Optional[list[str]] = None) -> list[str]:
    order = [first or LLM_MODEL] + (LLM_FALLBACKS if fallbacks is None else fallbacks)
    out: list[str] = []
    for m in order:
        if m not in out and m not in _unusable:
            out.append(m)
    return out


async def _call(model: str, system: str, user: str, json_mode: bool, params: Optional[dict[str, Any]] = None) -> str:
    """params: max_tokens, reasoning_effort 같은 추가 인자. 모델이 지원하지 않으면 빼고 다시 시도한다."""
    last: Optional[Exception] = None
    extra = dict(params or {})
    for attempt in range(MAX_RETRIES + 1):
        try:
            kwargs = dict(extra)
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            res = await get_client().chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                **kwargs,
            )
            return res.choices[0].message.content or ""
        except Exception as e:  # 타임아웃·호출 제한 등
            if is_auth_error(e) or is_quota_error(e):
                raise
            last = e
            low = str(e).lower()
            if json_mode and ("response_format" in low or "json_object" in low):
                json_mode = False  # 모델이 JSON 모드를 지원하지 않으면 프롬프트 지시만으로 진행
                continue
            unsupported = [k for k in extra if k in low]
            if unsupported and ("unsupported" in low or "not supported" in low or "invalid" in low):
                for k in unsupported:
                    extra.pop(k)  # 지원하지 않는 인자는 빼고 다시 호출
                continue
            await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM 호출 실패: {last}")


async def chat_text(
    system: str,
    user: str,
    model: Optional[str] = None,
    json_mode: bool = False,
    fallbacks: Optional[list[str]] = None,
    params: Optional[dict[str, Any]] = None,
) -> str:
    """model을 먼저 쓰고, 키 오류·크레딧 소진·한도 초과면 fallbacks(없으면 LLM_FALLBACKS) 순서로 넘어간다."""
    user = user[:MAX_INPUT_CHARS]
    last: Optional[Exception] = None
    for m in candidate_models(model, fallbacks):
        try:
            return await _call(m, system, user, json_mode, params)
        except Exception as e:
            if is_auth_error(e) or is_billing_error(e):
                _unusable.add(m)  # 키가 없거나 잘못됐거나 크레딧이 없음 → 잠시(ttl) 건너뜀
            elif not is_quota_error(e):
                raise
            last = e  # 한도 초과는 다음 후보로만 넘어감
    raise RuntimeError(f"사용할 수 있는 LLM이 없습니다. .env의 API 키와 크레딧을 확인하세요: {last}")


def _extract_json(raw: str) -> str:
    raw = raw.strip()
    return raw[raw.find("{") : raw.rfind("}") + 1]


def _skeleton(schema: type[BaseModel]) -> str:
    """스키마를 필드명: 설명/타입 형태의 간단한 예시 틀로 바꾼다."""
    fields = {}
    for name, f in schema.model_fields.items():
        fields[name] = f.description or str(f.annotation).replace("typing.", "")
    return json.dumps(fields, ensure_ascii=False, indent=1)


def _parse(schema: type[T], raw: str) -> T:
    data = json.loads(_extract_json(raw))
    # 모델이 스키마 형태({"properties": {...}})로 감싸서 답한 경우 값 부분을 꺼낸다
    if isinstance(data, dict) and "properties" in data and not (set(schema.model_fields) & set(data)):
        inner = data["properties"]
        if isinstance(inner, dict):
            data = inner
    return schema.model_validate(data)


async def chat_json(
    system: str,
    user: str,
    schema: type[T],
    model: Optional[str] = None,
    fallbacks: Optional[list[str]] = None,
    params: Optional[dict[str, Any]] = None,
) -> T:
    sys_prompt = (
        f"{system}\n\n출력 형식: 아래 필드를 가진 JSON 객체 하나만 출력하세요. "
        "필드 설명은 형식 안내일 뿐이며, 설명이나 스키마를 그대로 출력하지 말고 실제 값을 채우세요.\n"
        f"{_skeleton(schema)}"
    )
    last: Optional[Exception] = None
    for _ in range(3):
        raw = await chat_text(sys_prompt, user, model, json_mode=True, fallbacks=fallbacks, params=params)
        try:
            return _parse(schema, raw)
        except (ValidationError, ValueError) as e:
            last = e
    raise RuntimeError(f"JSON 파싱 실패: {last}")
