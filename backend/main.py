import os
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langfuse import observe
from langfuse.openai import AsyncOpenAI  # openai 대신
from pydantic import BaseModel

# LiteLLM 프록시(OpenAI 호환 API)를 통해 모든 LLM을 호출
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash")

app = FastAPI()
client = AsyncOpenAI(
    base_url=os.environ["LITELLM_BASE_URL"],
    api_key=os.environ["LITELLM_MASTER_KEY"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


@observe(name="chat")
async def token_stream(messages: list[dict]) -> AsyncIterator[str]:
    stream = await client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},  # 토큰 수 기록
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content

@app.post("/chat")
async def chat(req: ChatRequest):
    messages = [m.model_dump() for m in req.messages]
    return StreamingResponse(
        token_stream(messages), media_type="text/plain; charset=utf-8"
    )