import re

from .repository import Chunk


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in_chunk(quote: str, chunk: Chunk) -> bool:
    q = _norm(quote)
    return len(q) >= 8 and q in _norm(chunk.text)


def verify_claims(claims: list[dict], chunks: dict[str, Chunk]) -> list[dict]:
    """인용문이 지정한 청크 원문에 실제로 존재하는 주장만 남긴다."""
    verified = []
    for c in claims:
        chunk = chunks.get(str(c.get("chunk_id", "")))
        if chunk is None or not quote_in_chunk(str(c.get("quote", "")), chunk):
            continue
        verified.append(
            {
                "claim": c.get("claim", ""),
                "work_id": chunk.work_id,
                "chunk_id": chunk.chunk_id,
                "start": chunk.start,
                "end": chunk.end,
                "quote": c["quote"],
            }
        )
    return verified
