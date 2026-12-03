"""DB 조회 API (/db): 작품 목록·검색, 유사 작품, 질의 → 유사 청크 검색.

LLM 분석(ng_analysis, ng_features) 없이 적재된 데이터(ng_works, ng_chunks 임베딩, ng_ratings)만으로 동작한다.
- 유사 청크 검색: 질의를 bge-m3(1024차원)로 임베딩해 ng_chunks.embedding 과 코사인 거리로 HNSW 검색
- 유사 작품: 작품별 청크 임베딩 평균(단위 벡터)끼리의 코사인 유사도. 160편 × 1024 라서 처음 한 번 메모리에 올려 둔다.
"""
from __future__ import annotations

import asyncio
import threading
from typing import Any, Callable, Literal, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

router = APIRouter(prefix="/db", tags=["db"])

MIN_CHARS = 200  # 검색에서 뺄 짧은 청크 기준(문자)

SORTS = {
    "rating": "avg_rating DESC NULLS LAST, rating_count DESC",
    "count": "rating_count DESC, avg_rating DESC NULLS LAST",
    "title": "title ASC",
}


class NovelDB:
    """SQL 조회 모음. 테스트에서는 dsn과 embedder를 바꿔 끼운다."""

    def __init__(self, dsn: Optional[str] = None, embedder=None, maxconn: int = 4, min_chars: int = MIN_CHARS):
        from psycopg2.pool import ThreadedConnectionPool

        from novel_graph.config import database_url

        self.pool = ThreadedConnectionPool(1, maxconn, dsn or database_url())
        self._embedder = embedder
        self.min_chars = min_chars
        self._means: Optional[tuple[list[str], np.ndarray]] = None
        self._lock = threading.Lock()

    @property
    def embedder(self):
        if self._embedder is None:
            from novel_graph.embeddings import LiteLLMEmbedder

            self._embedder = LiteLLMEmbedder()
        return self._embedder

    def close(self) -> None:
        self.pool.closeall()

    def _run(self, fn: Callable[[Any], Any]) -> Any:
        from pgvector.psycopg2 import register_vector

        conn = self.pool.getconn()
        try:
            register_vector(conn)
            with conn.cursor() as cur:
                return fn(cur)
        finally:
            conn.rollback()
            self.pool.putconn(conn)

    # ---------- 통계 ----------
    def stats(self) -> dict:
        def fn(cur):
            cur.execute(
                "SELECT (SELECT COUNT(*) FROM ng_works), (SELECT COUNT(*) FROM ng_chunks),"
                " (SELECT COUNT(embedding) FROM ng_chunks), (SELECT COUNT(*) FROM ng_ratings),"
                " (SELECT COUNT(DISTINCT user_id) FROM ng_ratings), (SELECT COUNT(*) FROM ng_features)"
            )
            w, c, e, r, u, f = cur.fetchone()
            return {"works": w, "chunks": c, "embedded_chunks": e, "ratings": r, "users": u, "analyzed_works": f}

        return self._run(fn)

    # ---------- 작품 ----------
    def list_works(self, q: str = "", author: str = "", min_ratings: int = 0, sort: str = "rating", limit: int = 20, offset: int = 0) -> list[dict]:
        def fn(cur):
            sql = (
                "SELECT s.work_id, s.title, s.author, s.avg_rating, s.rating_count,"
                " (SELECT COUNT(*) FROM ng_chunks c WHERE c.work_id = s.work_id) AS n_chunks"
                " FROM ng_work_stats s WHERE s.rating_count >= %s"
            )
            args: list = [min_ratings]
            if q:
                sql += " AND (s.title ILIKE %s OR s.author ILIKE %s)"
                args += [f"%{q}%", f"%{q}%"]
            if author:
                sql += " AND s.author ILIKE %s"
                args.append(f"%{author}%")
            sql += f" ORDER BY {SORTS[sort]}, s.work_id LIMIT %s OFFSET %s"
            cur.execute(sql, args + [limit, offset])
            return [_work_row(r) for r in cur.fetchall()]

        return self._run(fn)

    def get_work(self, work_id: str) -> Optional[dict]:
        def fn(cur):
            cur.execute(
                "SELECT s.work_id, s.title, s.author, s.avg_rating, s.rating_count,"
                " (SELECT COUNT(*) FROM ng_chunks c WHERE c.work_id = s.work_id),"
                " w.source_url, w.extra"
                " FROM ng_work_stats s JOIN ng_works w USING (work_id) WHERE s.work_id = %s",
                (work_id,),
            )
            r = cur.fetchone()
            if not r:
                return None
            d = _work_row(r[:6])
            d["source_url"], d["extra"] = r[6], r[7] or {}
            cur.execute("SELECT rating, COUNT(*) FROM ng_ratings WHERE work_id = %s GROUP BY rating ORDER BY rating", (work_id,))
            d["rating_histogram"] = {int(k): int(v) for k, v in cur.fetchall()}
            return d

        return self._run(fn)

    def get_chunk(self, work_id: str, seq: int) -> Optional[dict]:
        def fn(cur):
            cur.execute(
                "SELECT chunk_id, work_id, seq, text, start_pos, end_pos FROM ng_chunks WHERE work_id = %s AND seq = %s",
                (work_id, seq),
            )
            r = cur.fetchone()
            return dict(zip(["chunk_id", "work_id", "seq", "text", "start", "end"], r)) if r else None

        return self._run(fn)

    # ---------- 유사 작품 (청크 임베딩 평균) ----------
    def _work_means(self) -> tuple[list[str], np.ndarray]:
        with self._lock:
            if self._means is None:

                def fn(cur):
                    cur.execute(
                        "SELECT work_id, AVG(embedding) FROM ng_chunks WHERE embedding IS NOT NULL GROUP BY work_id ORDER BY work_id"
                    )
                    return cur.fetchall()

                rows = self._run(fn)
                ids = [r[0] for r in rows]
                m = np.array([_np(r[1]) for r in rows], dtype=np.float32).reshape(len(rows), -1)
                n = np.linalg.norm(m, axis=1, keepdims=True)
                n[n == 0] = 1.0
                self._means = (ids, m / n)
            return self._means

    def reset_cache(self) -> None:
        with self._lock:
            self._means = None

    def similar_works(self, work_id: str, limit: int = 10) -> Optional[list[dict]]:
        ids, m = self._work_means()
        if work_id not in ids:
            return None
        i = ids.index(work_id)
        sims = m @ m[i]
        order = [j for j in np.argsort(-sims) if j != i][:limit]
        scores = {ids[j]: float(sims[j]) for j in order}
        works = {w["work_id"]: w for w in self._works_by_ids(list(scores))}
        return [{**works[w], "similarity": round(s, 4)} for w, s in scores.items() if w in works]

    def _works_by_ids(self, ids: list[str]) -> list[dict]:
        def fn(cur):
            cur.execute(
                "SELECT s.work_id, s.title, s.author, s.avg_rating, s.rating_count,"
                " (SELECT COUNT(*) FROM ng_chunks c WHERE c.work_id = s.work_id)"
                " FROM ng_work_stats s WHERE s.work_id = ANY(%s)",
                (ids,),
            )
            return [_work_row(r) for r in cur.fetchall()]

        return self._run(fn)

    # ---------- 질의 → 유사 청크 ----------
    def search_chunks_by_vector(
        self, vec, work_ids: Optional[list[str]] = None, limit: int = 5, ef_search: int = 100, min_chars: Optional[int] = None
    ) -> list[dict]:
        """min_chars보다 짧은 청크(장 제목, 한두 줄짜리 조각)는 아무 질의에나 비슷하게 걸려서 뺀다."""
        q = np.asarray(vec, dtype=np.float32)
        if min_chars is None:
            min_chars = self.min_chars

        def fn(cur):
            cur.execute("SET LOCAL hnsw.ef_search = %s", (max(ef_search, limit),))
            sql = (
                "SELECT c.chunk_id, c.work_id, w.title, w.author, c.seq, c.start_pos, c.end_pos, c.text,"
                " 1 - (c.embedding <=> %s) AS score"
                " FROM ng_chunks c JOIN ng_works w USING (work_id) WHERE c.embedding IS NOT NULL"
            )
            args: list = [q]
            if min_chars:
                sql += " AND (c.end_pos - c.start_pos) >= %s"
                args.append(min_chars)
            if work_ids:
                sql += " AND c.work_id = ANY(%s)"
                args.append(work_ids)
            sql += " ORDER BY c.embedding <=> %s LIMIT %s"
            cur.execute(sql, args + [q, limit])
            keys = ["chunk_id", "work_id", "title", "author", "seq", "start", "end", "text", "score"]
            out = [dict(zip(keys, r)) for r in cur.fetchall()]
            for d in out:
                d["score"] = round(float(d["score"]), 4)
            return out

        return self._run(fn)

    async def search_chunks(self, query: str, work_ids: Optional[list[str]] = None, limit: int = 5) -> list[dict]:
        vec = (await self.embedder.embed([query]))[0]
        return await asyncio.to_thread(self.search_chunks_by_vector, vec, work_ids, limit)

    def search_works_by_vector(self, vec, limit: int = 5, top_k: int = 3, candidates: int = 300) -> list[dict]:
        """작품 단위 검색: 가까운 청크 후보를 넉넉히 뽑아 작품별 상위 top_k 청크 점수 평균으로 순위를 매긴다.
        청크 하나만 우연히 비슷한 작품보다, 여러 청크가 꾸준히 비슷한 작품이 위로 온다."""
        hits = self.search_chunks_by_vector(vec, None, candidates, ef_search=candidates)
        by_work: dict[str, list[dict]] = {}
        for h in hits:
            by_work.setdefault(h["work_id"], []).append(h)
        ranked = []
        for wid, hs in by_work.items():
            hs.sort(key=lambda h: -h["score"])
            top = [h["score"] for h in hs[:top_k]]
            top += [0.0] * (top_k - len(top))  # 후보에 청크가 적게 걸린 작품은 불리하게
            ranked.append((sum(top) / top_k, wid, hs[:top_k]))
        ranked.sort(key=lambda x: -x[0])
        ranked = ranked[:limit]
        works = {w["work_id"]: w for w in self._works_by_ids([wid for _, wid, _ in ranked])}
        return [
            {
                **works.get(wid, {"work_id": wid}),
                "score": round(score, 4),
                "evidence": [{k: h[k] for k in ("chunk_id", "seq", "start", "end", "score", "text")} for h in hs],
            }
            for score, wid, hs in ranked
        ]

    async def search_works(self, query: str, limit: int = 5, top_k: int = 3) -> list[dict]:
        vec = (await self.embedder.embed([query]))[0]
        return await asyncio.to_thread(self.search_works_by_vector, vec, limit, top_k)


def _np(v) -> np.ndarray:
    """pgvector 값(Vector 객체 또는 배열)을 float32 배열로."""
    if hasattr(v, "to_numpy"):
        v = v.to_numpy()
    return np.asarray(v, dtype=np.float32)


def _work_row(r) -> dict:
    return {
        "work_id": r[0],
        "title": r[1],
        "author": r[2],
        "avg_rating": round(float(r[3]), 3) if r[3] is not None else None,
        "rating_count": int(r[4] or 0),
        "n_chunks": int(r[5] or 0),
    }


# ---------------- FastAPI 라우터 ----------------
_db: Optional[NovelDB] = None


def get_db() -> NovelDB:
    global _db
    if _db is None:
        _db = NovelDB()
    return _db


def configure(db: NovelDB) -> None:
    global _db
    _db = db


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    work_ids: Optional[list[str]] = None
    limit: int = Field(default=5, ge=1, le=50)


@router.get("/stats")
async def stats():
    return await asyncio.to_thread(get_db().stats)


@router.get("/works")
async def works(
    q: str = "",
    author: str = "",
    min_ratings: int = Query(0, ge=0),
    sort: Literal["rating", "count", "title"] = "rating",
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    return await asyncio.to_thread(get_db().list_works, q, author, min_ratings, sort, limit, offset)


@router.get("/works/{work_id}")
async def work(work_id: str):
    d = await asyncio.to_thread(get_db().get_work, work_id)
    if d is None:
        raise HTTPException(404, f"작품 없음: {work_id}")
    return d


@router.get("/works/{work_id}/similar")
async def similar(work_id: str, limit: int = Query(10, ge=1, le=50)):
    d = await asyncio.to_thread(get_db().similar_works, work_id, limit)
    if d is None:
        raise HTTPException(404, f"임베딩된 작품 없음: {work_id}")
    return d


@router.get("/works/{work_id}/chunks/{seq}")
async def chunk(work_id: str, seq: int):
    d = await asyncio.to_thread(get_db().get_chunk, work_id, seq)
    if d is None:
        raise HTTPException(404, "청크 없음")
    return d


@router.post("/search")
async def search(req: SearchRequest):
    try:
        return await get_db().search_chunks(req.query, req.work_ids, req.limit)
    except RuntimeError as e:  # 임베딩 모델 호출 실패(키 누락 등)
        raise HTTPException(503, str(e))


class WorkSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=50)
    top_k: int = Field(default=3, ge=1, le=10)


@router.post("/search/works")
async def search_works(req: WorkSearchRequest):
    """질의와 비슷한 작품 순위 (근거 청크 포함)."""
    try:
        return await get_db().search_works(req.query, req.limit, req.top_k)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
