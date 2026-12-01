import asyncio
import json
import os
from typing import Optional, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from .config import LLM_MODEL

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


async def chat_text(system: str, user: str, model: Optional[str] = None) -> str:
    user = user[:MAX_INPUT_CHARS]
    last: Optional[Exception] = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            res = await get_client().chat.completions.create(
                model=model or LLM_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return res.choices[0].message.content or ""
        except Exception as e:  # 타임아웃·호출 제한 등
            last = e
            await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM 호출 실패: {last}")


def _extract_json(raw: str) -> str:
    raw = raw.strip()
    return raw[raw.find("{") : raw.rfind("}") + 1]


async def chat_json(system: str, user: str, schema: type[T], model: Optional[str] = None) -> T:
    spec = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    sys_prompt = f"{system}\n\n반드시 아래 JSON 스키마를 따르는 JSON 객체만 출력하세요.\n{spec}"
    last: Optional[Exception] = None
    for _ in range(2):
        raw = await chat_text(sys_prompt, user, model)
        try:
            return schema.model_validate_json(_extract_json(raw))
        except (ValidationError, ValueError) as e:
            last = e
    raise RuntimeError(f"JSON 파싱 실패: {last}")
