"""메모리 기반 저장소. NovelRepository와 AnalysisStore를 모두 구현한다."""
import re
from typing import Optional

import numpy as np

from .lexical import hybrid_ids

from .embeddings import Embedder
from .repository import (
    BASELINE_AXIS,
    Chunk,
    Features,
    SimAxis,
    Work,
    WorkAnalysis,
    WorkFilter,
)
from .scoring import axis_pair_ranges
from .style import style_similarities
from .vecmath import cosine, cosine_matrix


def normalize_title(title: str) -> str:
    t = re.sub(r"\s*\([^)]*#\d+[^)]*\)\s*$", "", title)  # 시리즈 표기 제거
    return re.sub(r"[^a-z0-9가-힣]+", " ", t.lower()).strip()


class InMemoryRepository:
    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder = embedder
        self.works: dict[str, Work] = {}
        self.chunks: dict[str, list[Chunk]] = {}
        self.chunk_vecs: dict[str, dict[str, list[float]]] = {}
        self.features: dict[str, Features] = {}
        self.analyses: dict[str, WorkAnalysis] = {}

    # --- 적재 ---
    def add_work(self, work: Work, chunks: list[Chunk]) -> None:
        self.works[work.work_id] = work
        self.chunks[work.work_id] = sorted(chunks, key=lambda c: c.seq)

    # --- NovelRepository ---
    async def find_work(self, title: str) -> Optional[Work]:
        key = normalize_title(title)
        exact = [w for w in self.works.values() if normalize_title(w.title) == key]
        if exact:
            return exact[0]
        part = [w for w in self.works.values() if key and key in normalize_title(w.title)]
        return min(part, key=lambda w: len(w.title)) if part else None

    async def search_works(self, flt: WorkFilter, limit: int) -> list[Work]:
        ws = list(self.works.values())
        if flt.keyword:
            k = flt.keyword.lower()
            ws = [w for w in ws if k in w.title.lower() or k in (w.author or "").lower()]
        if flt.min_rating is not None:
            ws = [w for w in ws if (w.avg_rating or 0) >= flt.min_rating]
        if flt.min_rating_count is not None:
            ws = [w for w in ws if w.rating_count >= flt.min_rating_count]
        keys = {
            "rating": lambda w: (-(w.avg_rating or 0), -w.rating_count),
            "popularity": lambda w: -w.rating_count,
            "title": lambda w: w.title,
        }
        return sorted(ws, key=keys[flt.order_by])[:limit]

    async def get_works(self, work_ids: list[str]) -> list[Work]:
        return [self.works[i] for i in work_ids if i in self.works]

    def _vector(self, work_id: str, axis: SimAxis) -> Optional[list[float]]:
        f = self.features.get(work_id)
        if f is None:
            return None
        if axis == "content":
            return f.content_vec
        if axis == "narrative":
            return f.narrative_vec
        if axis == BASELINE_AXIS:
            return f.chunk_mean_vec
        return None

    async def similar_works(self, base_work_id: str, axis: SimAxis, limit: int) -> list[tuple[str, float]]:
        if base_work_id not in self.features:
            return []
        if axis == "style":
            scored = style_similarities({wid: f.style_stats for wid, f in self.features.items()}, base_work_id)
        else:
            base = self._vector(base_work_id, axis)
            if base is None:
                return []
            scored = []
            for wid in self.features:
                v = self._vector(wid, axis)
                if v is not None:
                    scored.append((wid, cosine(base, v)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    async def works_by_text(self, query: str, axis: SimAxis, limit: int) -> list[tuple[str, float]]:
        if self.embedder is None:
            raise RuntimeError("embedder가 필요합니다")
        q = (await self.embedder.embed([query]))[0]
        scored = []
        for wid in self.features:
            v = self._vector(wid, axis)
            if v is not None:
                scored.append((wid, cosine(q, v)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    async def search_chunks(
        self, query: str, work_ids: Optional[list[str]], limit: int, keyword_query: Optional[str] = None
    ) -> list[Chunk]:
        if self.embedder is None:
            raise RuntimeError("embedder가 필요합니다")
        ids = work_ids if work_ids else list(self.chunk_vecs)
        rows: list[Chunk] = []
        mats = []
        for wid in ids:
            vecs = self.chunk_vecs.get(wid, {})
            for c in self.chunks.get(wid, []):
                if c.chunk_id in vecs:
                    rows.append(c)
                    mats.append(vecs[c.chunk_id])
        if not rows:
            return []
        q = (await self.embedder.embed([query]))[0]
        sims = cosine_matrix(q, np.asarray(mats, dtype=np.float32))
        if keyword_query and work_ids:
            vec_ids = [rows[i].chunk_id for i in np.argsort(-sims)[:40]]
            by_id = {c.chunk_id: c for c in rows}
            return [by_id[i] for i in hybrid_ids(vec_ids, {i: c.text for i, c in by_id.items()}, keyword_query, limit)]
        order = np.argsort(-sims)[:limit]
        return [rows[i] for i in order]

    async def get_analysis(self, work_id: str) -> Optional[str]:
        a = self.analyses.get(work_id)
        if a is None:
            return None
        chars = ", ".join(c.get("name", "") for c in a.characters[:8])
        return f"{a.summary}\n주요 인물: {chars}" if chars else a.summary

    async def get_profile(self, work_id: str) -> dict[str, str]:
        a = self.analyses.get(work_id)
        if a is None:
            return {}
        texts = {"narrative": a.narrative_description, "content": a.content_description}
        return {k: v for k, v in texts.items() if v}

    async def pair_ranges(self) -> dict[str, tuple[float, float]]:
        vectors = {
            "content": {w: f.content_vec for w, f in self.features.items() if f.content_vec},
            "narrative": {w: f.narrative_vec for w, f in self.features.items() if f.narrative_vec},
            BASELINE_AXIS: {w: f.chunk_mean_vec for w, f in self.features.items() if f.chunk_mean_vec},
        }
        return axis_pair_ranges(vectors, {w: f.style_stats for w, f in self.features.items() if f.style_stats})

    # --- AnalysisStore ---
    async def list_work_ids(self) -> list[str]:
        return list(self.works)

    async def get_work(self, work_id: str) -> Optional[Work]:
        return self.works.get(work_id)

    async def get_chunks(self, work_id: str) -> list[Chunk]:
        return self.chunks.get(work_id, [])

    async def has_chunk_embeddings(self, work_id: str) -> bool:
        return len(self.chunk_vecs.get(work_id, {})) >= len(self.chunks.get(work_id, [])) > 0

    async def save_chunk_embeddings(self, work_id: str, vectors: dict[str, list[float]]) -> None:
        self.chunk_vecs.setdefault(work_id, {}).update(vectors)

    async def get_chunk_embeddings(self, work_id: str) -> dict[str, list[float]]:
        return self.chunk_vecs.get(work_id, {})

    async def save_analysis(self, work_id: str, analysis: WorkAnalysis) -> None:
        self.analyses[work_id] = analysis

    async def save_features(self, work_id: str, features: Features) -> None:
        self.features[work_id] = features
