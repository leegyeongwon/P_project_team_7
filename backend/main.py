import os
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


@app.get("/check_signal")
def send_signal():
    # 이 부분에 DB 조회 로직을 추가
    return {"message": "수신 완료"}


@app.post("/chat")
async def chat(req: ChatRequest):
    # Gemini는 assistant 대신 "model" 역할을 사용
    contents = [
        types.Content(
            role="model" if m.role == "assistant" else "user",
            parts=[types.Part(text=m.content)],
        )
        for m in req.messages
    ]

    async def token_stream() -> AsyncIterator[str]:
        stream = await client.aio.models.generate_content_stream(
            model=MODEL, contents=contents
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text

    return StreamingResponse(token_stream(), media_type="text/plain; charset=utf-8")