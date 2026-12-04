"""전처리 결과(data/processed)를 PostgreSQL(ng_* 테이블)에 적재한다.

스키마는 novel_graph/schema.sql 을 그대로 쓴다 (work_id = 구텐베르크 pg_id).
여러 번 실행해도 결과가 같다(upsert). 청크 본문이 바뀐 경우에만 그 청크의 임베딩을 비워
분석 단계에서 다시 만들게 하고, 줄어든 청크(이전 실행의 남은 seq)는 지운다.

실행 (컨테이너 안, /app = backend 폴더):
    python -m dataset.load --data data/processed
    python -m dataset.load --data data/processed --only 42671,84      # 일부 작품만
    python -m dataset.load --data data/processed --skip-ratings
분석(임베딩·LLM 분석)은 비용이 크므로 따로 실행한다:
    python -m dataset.load --data data/processed --analyze 42671,84
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import psycopg2
from psycopg2.extras import Json, execute_values

from novel_graph.config import database_url
from novel_graph.postgres_repo import init_schema

WORK_SQL = (
    "INSERT INTO ng_works (work_id, title, author, source_url, extra) VALUES %s "
    "ON CONFLICT (work_id) DO UPDATE SET title=EXCLUDED.title, author=EXCLUDED.author, "
    "source_url=EXCLUDED.source_url, extra=EXCLUDED.extra"
)
# 본문이 바뀐 청크만 임베딩을 NULL 로 되돌린다
CHUNK_SQL = (
    "INSERT INTO ng_chunks (chunk_id, work_id, seq, text, start_pos, end_pos) VALUES %s "
    "ON CONFLICT (chunk_id) DO UPDATE SET seq=EXCLUDED.seq, text=EXCLUDED.text, "
    "start_pos=EXCLUDED.start_pos, end_pos=EXCLUDED.end_pos, "
    "embedding = CASE WHEN ng_chunks.text = EXCLUDED.text THEN ng_chunks.embedding ELSE NULL END"
)
RATING_SQL = (
    "INSERT INTO ng_ratings (user_id, work_id, rating) VALUES %s "
    "ON CONFLICT (user_id, work_id) DO UPDATE SET rating=EXCLUDED.rating"
)


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_works(cur, data: Path, only: Optional[set[str]]) -> list[str]:
    rows, ids = [], []
    for w in read_jsonl(data / "works.jsonl"):
        if only and w["work_id"] not in only:
            continue
        if not w.get("text_file"):
            continue  # 원문이 없는 작품은 넣지 않는다 (평점도 FK가 없으므로 따로 남음)
        extra = {
            "goodreads_book_ids": w["book_ids"],
            "goodreads_titles": w["titles"],
            "pg_file_id": w["pg_file_id"],
            "n_chars": w["n_chars"],
            "n_chunks": w["n_chunks"],
            "author_source": w["author_source"],
        }
        rows.append((w["work_id"], w["title"], w["author"], w["source_url"], Json(extra)))
        ids.append(w["work_id"])
    execute_values(cur, WORK_SQL, rows, page_size=500)
    return ids


def load_chunks(cur, data: Path, work_ids: set[str]) -> int:
    n = 0
    max_seq: dict[str, int] = defaultdict(lambda: -1)
    batch: list[tuple] = []
    for c in read_jsonl(data / "chunks.jsonl"):
        if c["work_id"] not in work_ids:
            continue
        batch.append((c["chunk_id"], c["work_id"], c["seq"], c["text"], c["start"], c["end"]))
        max_seq[c["work_id"]] = max(max_seq[c["work_id"]], c["seq"])
        if len(batch) >= 2000:
            execute_values(cur, CHUNK_SQL, batch, page_size=500)
            n += len(batch)
            batch.clear()
    if batch:
        execute_values(cur, CHUNK_SQL, batch, page_size=500)
        n += len(batch)
    # 다시 자르면서 개수가 줄어든 작품의 남은 청크 삭제
    for wid in work_ids:
        cur.execute("DELETE FROM ng_chunks WHERE work_id=%s AND seq>%s", (wid, max_seq[wid]))
    return n


def load_ratings(cur, data: Path, work_ids: set[str]) -> int:
    with (data / "ratings.csv").open(encoding="utf8", newline="") as f:
        rows = [(r["user_id"], r["work_id"], int(r["rating"])) for r in csv.DictReader(f) if r["work_id"] in work_ids]
    execute_values(cur, RATING_SQL, rows, page_size=5000)
    return len(rows)


def load_all(data: Path, dsn: Optional[str] = None, only: Optional[set[str]] = None, ratings: bool = True) -> dict:
    dsn = dsn or database_url()
    init_schema(dsn)
    t0 = time.time()
    conn = psycopg2.connect(dsn)
    try:
        with conn, conn.cursor() as cur:  # 하나의 트랜잭션: 실패하면 전부 되돌림
            ids = load_works(cur, data, only)
            n_chunks = load_chunks(cur, data, set(ids))
            n_ratings = load_ratings(cur, data, set(ids)) if ratings else 0
    finally:
        conn.close()
    return {"works": len(ids), "chunks": n_chunks, "ratings": n_ratings, "seconds": round(time.time() - t0, 1)}


async def analyze(work_ids: list[str], concurrency: int, cache_dir: str) -> dict:
    """윤성님 분석 그래프로 청크 임베딩 + 작품 분석/특징 벡터를 만든다 (LiteLLM 필요)."""
    from novel_graph.analysis import analyze_works, build_analysis_graph
    from novel_graph.embeddings import LiteLLMEmbedder
    from novel_graph.postgres_repo import PostgresRepository

    emb = LiteLLMEmbedder()
    repo = PostgresRepository(embedder=emb)
    try:
        graph = build_analysis_graph(repo, emb, cache_dir=cache_dir)
        return await analyze_works(graph, work_ids, concurrency=concurrency)
    finally:
        repo.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--dsn", default=None, help="기본값: 환경변수 DATABASE_URL")
    ap.add_argument("--only", default="", help="적재할 work_id 목록 (쉼표 구분)")
    ap.add_argument("--skip-ratings", action="store_true")
    ap.add_argument("--analyze", default="", help="적재 후 분석할 work_id 목록 (쉼표 구분, 'all' 가능)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--cache-dir", default="/app/cache")
    a = ap.parse_args()

    only = {x.strip() for x in a.only.split(",") if x.strip()} or None
    print(json.dumps(load_all(Path(a.data), a.dsn, only, not a.skip_ratings), ensure_ascii=False))

    if a.analyze:
        if a.analyze == "all":
            ids = [w["work_id"] for w in read_jsonl(Path(a.data) / "works.jsonl") if w.get("text_file")]
        else:
            ids = [x.strip() for x in a.analyze.split(",") if x.strip()]
        res = asyncio.run(analyze(ids, a.concurrency, a.cache_dir))
        failed = {k: v for k, v in res.items() if v}
        print(json.dumps({"analyzed": len(res) - len(failed), "failed": failed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
