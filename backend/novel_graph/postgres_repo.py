"""PostgreSQL + pgvector 기반 저장소 (schema.sql 참고)."""
import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import Json, execute_values
from psycopg2.pool import ThreadedConnectionPool

from .config import database_url
from .embeddings import Embedder
from .lexical import hybrid_ids
from .memory_repo import normalize_title
from .repository import (
    BASELINE_AXIS,
    PROFILE_FIELDS,
    Chunk,
    Features,
    SimAxis,
    Work,
    WorkAnalysis,
    WorkFilter,
)
from .scoring import axis_pair_ranges
from .style import style_similarities


SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_VEC_COLUMN = {"content": "content_vec", "narrative": "narrative_vec", BASELINE_AXIS: "chunk_mean_vec"}


def _to_list(v) -> list[float]:
    return v.to_list() if hasattr(v, "to_list") else [float(x) for x in v]


def init_schema(dsn: Optional[str] = None) -> None:
    conn = psycopg2.connect(dsn or database_url())
    try:
        with conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with conn, conn.cursor() as cur:
            cur.execute(SCHEMA_PATH.read_text(encoding="utf8"))
    finally:
        conn.close()


class PostgresRepository:
    def __init__(self, embedder: Optional[Embedder] = None, dsn: Optional[str] = None, maxconn: int = 8):
        self.embedder = embedder
        self.pool = ThreadedConnectionPool(1, maxconn, dsn or database_url())
        self._profile_cols: Optional[dict[str, str]] = None  # get_profile이 읽을 수 있는 칸 (처음 호출 때 확인)
        self._pair_ranges: Optional[dict[str, tuple[float, float]]] = None  # 처음 호출 때 계산, 특징이 저장되면 다시

    def close(self) -> None:
        self.pool.closeall()

    async def _run(self, fn: Callable[[Any], Any]) -> Any:
        def job():
            conn = self.pool.getconn()
            try:
                register_vector(conn)
                with conn.cursor() as cur:
                    out = fn(cur)
                conn.commit()
                return out
            except Exception:
                conn.rollback()
                raise
            finally:
                self.pool.putconn(conn)

        return await asyncio.to_thread(job)

    @staticmethod
    def _work(row) -> Work:
        return Work(
            work_id=row[0],
            title=row[1],
            author=row[2],
            avg_rating=row[3],
            rating_count=row[4] or 0,
        )

    # --- 적재(upsert) ---
    async def upsert_work(self, work: Work, chunks: list[Chunk]) -> None:
        def fn(cur):
            cur.execute(
                "INSERT INTO ng_works (work_id, title, author, extra) VALUES (%s,%s,%s,%s) "
                "ON CONFLICT (work_id) DO UPDATE SET title=EXCLUDED.title, author=EXCLUDED.author, extra=EXCLUDED.extra",
                (work.work_id, work.title, work.author, Json(work.extra)),
            )
            execute_values(
                cur,
                "INSERT INTO ng_chunks (chunk_id, work_id, seq, text, start_pos, end_pos) VALUES %s "
                "ON CONFLICT (chunk_id) DO UPDATE SET text=EXCLUDED.text, seq=EXCLUDED.seq, "
                "start_pos=EXCLUDED.start_pos, end_pos=EXCLUDED.end_pos",
                [(c.chunk_id, c.work_id, c.seq, c.text, c.start, c.end) for c in chunks],
                page_size=500,
            )

        await self._run(fn)

    async def load_ratings(self, rows: list[tuple[str, str, int]]) -> None:
        rows = list({(u, w): (u, w, r) for u, w, r in rows}.values())  # (유저, 작품) 중복은 마지막 값 사용

        def fn(cur):
            execute_values(
                cur,
                "INSERT INTO ng_ratings (user_id, work_id, rating) VALUES %s "
                "ON CONFLICT (user_id, work_id) DO UPDATE SET rating=EXCLUDED.rating",
                rows,
                page_size=5000,
            )

        await self._run(fn)

    # --- NovelRepository ---
    async def _all_stats(self) -> list[Work]:
        def fn(cur):
            cur.execute("SELECT work_id, title, author, avg_rating, rating_count FROM ng_work_stats")
            return [self._work(r) for r in cur.fetchall()]

        return await self._run(fn)

    async def find_work(self, title: str) -> Optional[Work]:
        key = normalize_title(title)
        works = await self._all_stats()
        exact = [w for w in works if normalize_title(w.title) == key]
        if exact:
            return exact[0]
        part = [w for w in works if key and key in normalize_title(w.title)]
        return min(part, key=lambda w: len(w.title)) if part else None

    async def search_works(self, flt: WorkFilter, limit: int) -> list[Work]:
        where, args = [], []
        if flt.keyword:
            where.append("(title ILIKE %s OR author ILIKE %s)")
            args += [f"%{flt.keyword}%"] * 2
        if flt.min_rating is not None:
            where.append("avg_rating >= %s")
            args.append(flt.min_rating)
        if flt.min_rating_count is not None:
            where.append("rating_count >= %s")
            args.append(flt.min_rating_count)
        order = {
            "rating": "avg_rating DESC NULLS LAST, rating_count DESC",
            "popularity": "rating_count DESC",
            "title": "title",
        }[flt.order_by]
        sql = "SELECT work_id, title, author, avg_rating, rating_count FROM ng_work_stats"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += f" ORDER BY {order} LIMIT %s"

        def fn(cur):
            cur.execute(sql, args + [limit])
            return [self._work(r) for r in cur.fetchall()]

        return await self._run(fn)

    async def get_works(self, work_ids: list[str]) -> list[Work]:
        def fn(cur):
            cur.execute(
                "SELECT work_id, title, author, avg_rating, rating_count FROM ng_work_stats WHERE work_id = ANY(%s)",
                (work_ids,),
            )
            by_id = {r[0]: self._work(r) for r in cur.fetchall()}
            return [by_id[i] for i in work_ids if i in by_id]

        return await self._run(fn)

    async def similar_works(self, base_work_id: str, axis: SimAxis, limit: int) -> list[tuple[str, float]]:
        if axis == "style":

            def fn(cur):
                cur.execute("SELECT work_id, style_stats FROM ng_features")
                return cur.fetchall()

            rows = await self._run(fn)
            out = style_similarities({wid: s for wid, s in rows}, base_work_id)
            return sorted(out, key=lambda x: x[1], reverse=True)[:limit]

        col = _VEC_COLUMN[axis]

        def fn2(cur):
            cur.execute(
                f"SELECT work_id, 1 - ({col} <=> (SELECT {col} FROM ng_features WHERE work_id=%s)) AS sim "
                f"FROM ng_features WHERE {col} IS NOT NULL "
                f"ORDER BY {col} <=> (SELECT {col} FROM ng_features WHERE work_id=%s) LIMIT %s",
                (base_work_id, base_work_id, limit),
            )
            return [(r[0], float(r[1])) for r in cur.fetchall() if r[1] is not None]

        return await self._run(fn2)

    async def works_by_text(self, query: str, axis: str, limit: int) -> list[tuple[str, float]]:
        """질의 문장을 임베딩해 작품 벡터(내용/서사/청크 평균)와의 코사인 유사도로 순위를 매긴다."""
        if self.embedder is None:
            raise RuntimeError("embedder가 필요합니다")
        col = _VEC_COLUMN[axis]
        q = np.asarray((await self.embedder.embed([query]))[0], dtype=np.float32)

        def fn(cur):
            cur.execute(
                f"SELECT work_id, 1 - ({col} <=> %s) FROM ng_features WHERE {col} IS NOT NULL ORDER BY {col} <=> %s LIMIT %s",
                (q, q, limit),
            )
            return [(r[0], float(r[1])) for r in cur.fetchall()]

        return await self._run(fn)

    async def search_chunks(
        self, query: str, work_ids: Optional[list[str]], limit: int, keyword_query: Optional[str] = None
    ) -> list[Chunk]:
        if self.embedder is None:
            raise RuntimeError("embedder가 필요합니다")
        q = np.asarray((await self.embedder.embed([query]))[0], dtype=np.float32)
        hybrid = bool(keyword_query and work_ids)
        vec_limit = max(limit, 40) if hybrid else limit

        def fn(cur):
            sql = "SELECT chunk_id, work_id, seq, text, start_pos, end_pos FROM ng_chunks WHERE embedding IS NOT NULL"
            args: list = []
            if work_ids:
                sql += " AND work_id = ANY(%s)"
                args.append(work_ids)
            sql += " ORDER BY embedding <=> %s LIMIT %s"
            cur.execute(sql, args + [q, vec_limit])
            vec = [Chunk(work_id=r[1], chunk_id=r[0], seq=r[2], text=r[3], start=r[4], end=r[5]) for r in cur.fetchall()]
            if not hybrid:
                return vec
            cur.execute(
                "SELECT chunk_id, work_id, seq, text, start_pos, end_pos FROM ng_chunks WHERE work_id = ANY(%s)", (work_ids,)
            )
            every = {r[0]: Chunk(work_id=r[1], chunk_id=r[0], seq=r[2], text=r[3], start=r[4], end=r[5]) for r in cur.fetchall()}
            ids = hybrid_ids([c.chunk_id for c in vec], {i: c.text for i, c in every.items()}, keyword_query, limit)
            return [every[i] for i in ids]

        return await self._run(fn)

    async def get_analysis(self, work_id: str) -> Optional[str]:
        def fn(cur):
            cur.execute("SELECT summary, characters FROM ng_analysis WHERE work_id=%s", (work_id,))
            return cur.fetchone()

        row = await self._run(fn)
        if row is None:
            return None
        names = ", ".join(c.get("name", "") for c in (row[1] or [])[:8])
        return f"{row[0]}\n주요 인물: {names}" if names else row[0]

    async def get_profile(self, work_id: str) -> dict[str, str]:
        # 분위기·문체 설명 칸이 아직 없는 DB에서는 있는 칸만 읽는다
        def fn(cur):
            if self._profile_cols is None:
                cur.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_name='ng_analysis' AND column_name = ANY(%s)",
                    (list(PROFILE_FIELDS.values()),),
                )
                have = {r[0] for r in cur.fetchall()}
                self._profile_cols = {k: c for k, c in PROFILE_FIELDS.items() if c in have}
            cols = self._profile_cols
            if not cols:
                return {}
            cur.execute(f"SELECT {', '.join(cols.values())} FROM ng_analysis WHERE work_id=%s", (work_id,))
            row = cur.fetchone()
            return {k: v for k, v in zip(cols, row) if v} if row else {}

        return await self._run(fn)

    # --- AnalysisStore ---
    async def list_work_ids(self) -> list[str]:
        def fn(cur):
            cur.execute("SELECT work_id FROM ng_works ORDER BY work_id")
            return [r[0] for r in cur.fetchall()]

        return await self._run(fn)

    async def get_work(self, work_id: str) -> Optional[Work]:
        got = await self.get_works([work_id])
        return got[0] if got else None

    async def get_chunks(self, work_id: str) -> list[Chunk]:
        def fn(cur):
            cur.execute(
                "SELECT chunk_id, work_id, seq, text, start_pos, end_pos FROM ng_chunks WHERE work_id=%s ORDER BY seq",
                (work_id,),
            )
            return [Chunk(work_id=r[1], chunk_id=r[0], seq=r[2], text=r[3], start=r[4], end=r[5]) for r in cur.fetchall()]

        return await self._run(fn)

    async def has_chunk_embeddings(self, work_id: str) -> bool:
        def fn(cur):
            cur.execute(
                "SELECT COUNT(*) FILTER (WHERE embedding IS NULL), COUNT(*) FROM ng_chunks WHERE work_id=%s",
                (work_id,),
            )
            return cur.fetchone()

        missing, total = await self._run(fn)
        return total > 0 and missing == 0

    async def save_chunk_embeddings(self, work_id: str, vectors: dict[str, list[float]]) -> None:
        def fn(cur):
            execute_values(
                cur,
                "UPDATE ng_chunks AS c SET embedding = v.emb::vector FROM (VALUES %s) AS v(chunk_id, emb) "
                "WHERE c.chunk_id = v.chunk_id",
                [(cid, json.dumps(v)) for cid, v in vectors.items()],
                page_size=200,
            )

        await self._run(fn)

    async def get_chunk_embeddings(self, work_id: str) -> dict[str, list[float]]:
        def fn(cur):
            cur.execute("SELECT chunk_id, embedding FROM ng_chunks WHERE work_id=%s AND embedding IS NOT NULL", (work_id,))
            return {r[0]: _to_list(r[1]) for r in cur.fetchall()}

        return await self._run(fn)

    async def save_analysis(self, work_id: str, a: WorkAnalysis) -> None:
        def fn(cur):
            cur.execute(
                "INSERT INTO ng_analysis (work_id, summary, content_description, narrative_description, characters, events) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (work_id) DO UPDATE SET summary=EXCLUDED.summary, "
                "content_description=EXCLUDED.content_description, narrative_description=EXCLUDED.narrative_description, "
                "characters=EXCLUDED.characters, events=EXCLUDED.events",
                (work_id, a.summary, a.content_description, a.narrative_description, Json(a.characters), Json(a.events)),
            )

        await self._run(fn)

    async def pair_ranges(self) -> dict[str, tuple[float, float]]:
        if self._pair_ranges is None:

            def fn(cur):
                cur.execute("SELECT work_id, style_stats, content_vec, narrative_vec, chunk_mean_vec FROM ng_features")
                return cur.fetchall()

            rows = await self._run(fn)
            vectors: dict[str, dict[str, Any]] = {"content": {}, "narrative": {}, BASELINE_AXIS: {}}
            for wid, style, content, narrative, chunk_mean in rows:
                for axis, v in (("content", content), ("narrative", narrative), (BASELINE_AXIS, chunk_mean)):
                    if v is not None:  # pgvector는 칸 형식에 따라 numpy 배열 또는 Vector 객체를 돌려준다
                        vectors[axis][wid] = v.to_numpy() if hasattr(v, "to_numpy") else v
            style_stats = {wid: s for wid, s, *_ in rows if s}
            self._pair_ranges = await asyncio.to_thread(axis_pair_ranges, vectors, style_stats)
        return self._pair_ranges

    async def save_features(self, work_id: str, f: Features) -> None:
        self._pair_ranges = None
        def fn(cur):
            cur.execute(
                "INSERT INTO ng_features (work_id, style_stats, content_vec, narrative_vec, chunk_mean_vec) "
                "VALUES (%s,%s,%s,%s,%s) ON CONFLICT (work_id) DO UPDATE SET style_stats=EXCLUDED.style_stats, "
                "content_vec=EXCLUDED.content_vec, narrative_vec=EXCLUDED.narrative_vec, chunk_mean_vec=EXCLUDED.chunk_mean_vec",
                (
                    work_id,
                    f.style_stats,
                    np.asarray(f.content_vec, dtype=np.float32),
                    np.asarray(f.narrative_vec, dtype=np.float32),
                    None if f.chunk_mean_vec is None else np.asarray(f.chunk_mean_vec, dtype=np.float32),
                ),
            )

        await self._run(fn)
