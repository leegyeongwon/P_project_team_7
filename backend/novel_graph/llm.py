import asyncio
import json
import os
from typing import Optional, TypeVar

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


_unusable: set[str] = set()  # 키 오류로 사용할 수 없다고 확인된 모델


def candidate_models(first: Optional[str], fallbacks: Optional[list[str]] = None) -> list[str]:
    order = [first or LLM_MODEL] + (LLM_FALLBACKS if fallbacks is None else fallbacks)
    out: list[str] = []
    for m in order:
        if m not in out and m not in _unusable:
            out.append(m)
    return out


async def _call(model: str, system: str, user: str, json_mode: bool) -> str:
    last: Optional[Exception] = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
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
            if is_auth_error(e):
                raise
            last = e
            low = str(e).lower()
            if json_mode and ("response_format" in low or "json_object" in low):
                json_mode = False  # 모델이 JSON 모드를 지원하지 않으면 프롬프트 지시만으로 진행
                continue
            await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM 호출 실패: {last}")


async def chat_text(system: str, user: str, model: Optional[str] = None, json_mode: bool = False) -> str:
    user = user[:MAX_INPUT_CHARS]
    last: Optional[Exception] = None
    for m in candidate_models(model):
        try:
            return await _call(m, system, user, json_mode)
        except Exception as e:
            if not is_auth_error(e):
                raise
            _unusable.add(m)  # 이 모델의 키가 없거나 잘못됨 → 다음 후보로
            last = e
    raise RuntimeError(f"사용할 수 있는 LLM이 없습니다. .env의 API 키를 확인하세요: {last}")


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


async def chat_json(system: str, user: str, schema: type[T], model: Optional[str] = None) -> T:
    sys_prompt = (
        f"{system}\n\n출력 형식: 아래 필드를 가진 JSON 객체 하나만 출력하세요. "
        "필드 설명은 형식 안내일 뿐이며, 설명이나 스키마를 그대로 출력하지 말고 실제 값을 채우세요.\n"
        f"{_skeleton(schema)}"
    )
    last: Optional[Exception] = None
    for _ in range(3):
        raw = await chat_text(sys_prompt, user, model, json_mode=True)
        try:
            return _parse(schema, raw)
        except (ValidationError, ValueError) as e:
            last = e
    raise RuntimeError(f"JSON 파싱 실패: {last}")
