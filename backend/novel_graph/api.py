from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .graph import build_graph
from .repository import NovelRepository

router = APIRouter(prefix="/graph", tags=["graph"])
_graph = None


def configure(repo: NovelRepository, model: Optional[str] = None) -> None:
    global _graph
    _graph = build_graph(repo, model)


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    query: str
    history: list[HistoryItem] = []


class AskResponse(BaseModel):
    answer: str
    intent: Optional[str] = None
    works: list[dict] = []
    citations: list[dict] = []


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    if _graph is None:
        raise HTTPException(status_code=503, detail="graph not configured")
    out = await _graph.ainvoke(
        {"query": req.query, "history": [h.model_dump() for h in req.history]}
    )
    d = out.get("decision")
    return AskResponse(
        answer=out.get("answer", ""),
        intent=d.intent if d else None,
        works=out.get("works", []),
        citations=out.get("citations", []),
    )
