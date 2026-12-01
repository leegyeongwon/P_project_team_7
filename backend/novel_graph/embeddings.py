import asyncio
import hashlib
import re
from typing import Optional, Protocol

import numpy as np

from . import llm
from .config import EMBED_BATCH, EMBED_DIM, EMBED_MODEL


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class LiteLLMEmbedder:
    """LiteLLM 게이트웨이(OpenAI 호환 /embeddings)를 사용하는 임베더."""

    def __init__(self, model: str = EMBED_MODEL, dim: int = EMBED_DIM, batch: int = EMBED_BATCH):
        self.model, self.dim, self.batch = model, dim, batch

    async def _one_batch(self, texts: list[str]) -> list[list[float]]:
        last: Optional[Exception] = None
        for attempt in range(llm.MAX_RETRIES + 1):
            try:
                res = await llm.get_client().embeddings.create(
                    model=self.model,
                    input=[t[:8000] if t.strip() else " " for t in texts],
                    dimensions=self.dim,
                )
                return [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
            except Exception as e:
                last = e
                await asyncio.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"임베딩 호출 실패: {last}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            out.extend(await self._one_batch(texts[i : i + self.batch]))
        return out


class HashingEmbedder:
    """외부 호출 없이 동작하는 특징 해싱 기반 임베더(단어 단위, 결정적)."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z']+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        n = float(np.linalg.norm(v))
        return (v / n if n else v).tolist()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]
