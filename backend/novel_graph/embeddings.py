import asyncio
import hashlib
import os
import re
import time
from typing import Optional, Protocol

import numpy as np

from . import llm
from .config import EMBED_BATCH, EMBED_DIM, EMBED_FALLBACKS, EMBED_MODEL


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class LiteLLMEmbedder:
    """LiteLLM 게이트웨이(OpenAI 호환 /embeddings)를 사용하는 임베더."""

    def __init__(
        self,
        model: str = EMBED_MODEL,
        dim: int = EMBED_DIM,
        batch: int = EMBED_BATCH,
        fallbacks: Optional[list[str]] = None,
    ):
        self.model, self.dim, self.batch = model, dim, batch
        self.fallbacks = EMBED_FALLBACKS if fallbacks is None else fallbacks

    async def _one_batch(self, texts: list[str]) -> list[list[float]]:
        tried: list[str] = []
        last: Optional[Exception] = None
        for m in [self.model] + [f for f in self.fallbacks if f != self.model]:
            if m in llm._unusable:
                continue
            tried.append(m)
            try:
                out = await self._one_batch_model(m, texts)
                self.model = m  # 동작이 확인된 모델을 이후에도 사용
                return out
            except Exception as e:
                if not llm.is_auth_error(e):
                    raise
                llm._unusable.add(m)  # 키가 없거나 잘못됨 → 다음 후보로
                last = e
        raise RuntimeError(f"사용할 수 있는 임베딩 모델이 없습니다. .env의 API 키를 확인하세요 (시도: {tried}): {last}")

    async def _one_batch_model(self, model: str, texts: list[str]) -> list[list[float]]:
        last: Optional[Exception] = None
        attempt = rate_waits = 0
        while attempt <= llm.MAX_RETRIES:
            try:
                # Embedding_test.py와 같은 방식: model + input만 보냄 (bge-m3는 1024차원 고정이라 dimensions 미지정)
                res = await llm.get_client().embeddings.create(
                    model=model,
                    input=[t[:8000] if t.strip() else " " for t in texts],
                    encoding_format="float",
                )
                vecs = [d.embedding for d in sorted(res.data, key=lambda d: d.index)]
            except Exception as e:
                if llm.is_auth_error(e):
                    raise
                last = e
                msg = str(e)
                if "no credits" in msg or "insufficient_quota" in msg:
                    break  # 잔액·할당량 소진은 기다려도 해결되지 않으므로 즉시 실패
                if ("429" in msg or "RateLimit" in msg) and rate_waits < 12:
                    # 호출 제한: 안내된 대기 시간만큼 기다린 뒤 재시도(재시도 횟수에 포함하지 않음)
                    m = re.search(r"retry in ([\d.]+)s", msg)
                    rate_waits += 1
                    await asyncio.sleep(min(70.0, float(m.group(1)) + 2 if m else 30.0))
                    continue
                attempt += 1
                await asyncio.sleep(2.0 * attempt)
                continue
            bad = {len(v) for v in vecs if len(v) != self.dim}
            if bad:
                raise RuntimeError(f"임베딩 차원 불일치: 모델 {model} 결과 {sorted(bad)}차원, 기대값 {self.dim} (EMBED_DIM과 DB 스키마 확인)")
            return vecs
        raise RuntimeError(f"임베딩 호출 실패: {last}")

    def _tpm(self) -> int:
        """분당 토큰 상한. Gemini 무료 키는 분당 약 3만 토큰이라 기본 25000으로 제한한다(0이면 제한 없음)."""
        default = "25000" if "gemini" in self.model else "0"
        return int(os.getenv("EMBED_TPM", default))

    @staticmethod
    def _est_tokens(text: str) -> int:
        return max(1, min(len(text), 8000) // 3)  # 보수적 추정(실제는 영어 약 4자/토큰)

    def _groups(self, texts: list[str], tpm: int) -> list[list[str]]:
        groups: list[list[str]] = []
        cur: list[str] = []
        cur_tokens = 0
        for t in texts:
            tok = self._est_tokens(t)
            if cur and (len(cur) >= self.batch or (tpm and cur_tokens + tok > tpm)):
                groups.append(cur)
                cur, cur_tokens = [], 0
            cur.append(t)
            cur_tokens += tok
        if cur:
            groups.append(cur)
        return groups

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        rpm = int(os.getenv("EMBED_RPM", "0"))  # 분당 처리할 텍스트 수 상한(0이면 제한 없음)
        tpm = self._tpm()
        for part in self._groups(texts, tpm):
            t0 = time.monotonic()
            out.extend(await self._one_batch(part))
            wait = 0.0
            if rpm:
                wait = max(wait, len(part) * 60.0 / rpm)
            if tpm:
                wait = max(wait, sum(self._est_tokens(t) for t in part) * 60.0 / tpm)
            wait -= time.monotonic() - t0
            if wait > 0:
                await asyncio.sleep(wait)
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
