"""dataset/api.py(/db) 테스트. 실제 PostgreSQL+pgvector가 필요하다.

TEST_DATABASE_URL 에 빈 DB 주소를 주면 실행된다 (예: postgresql://postgres:password@localhost:5432/ng_test).
테이블을 매번 새로 만들기 때문에 실제 데이터가 있는 DB를 쓰면 안 된다.
"""
import asyncio
import os
from pathlib import Path

import pytest

DSN = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL 미설정")

SCHEMA = Path(__file__).resolve().parents[1] / "novel_graph" / "schema.sql"

WORKS = {
    "1": ("Moby Dick", "Herman Melville", ["the whale hunted the sea captain ship", "harpoon whale ocean sailors ship"]),
    "2": ("Sea Wolf", "Jack London", ["sea storm ship crew sailors ocean", "captain ship storm whale sea"]),
    "3": ("Emma", "Jane Austen", ["a quiet love story in the village", "marriage ball village love letters"]),
}


@pytest.fixture(scope="module")
def db():
    import psycopg2
    from pgvector.psycopg2 import register_vector

    from dataset.api import NovelDB
    from novel_graph.embeddings import HashingEmbedder

    emb = HashingEmbedder(dim=1024)
    conn = psycopg2.connect(DSN)
    with conn, conn.cursor() as cur:
        cur.execute("DROP VIEW IF EXISTS ng_work_stats; DROP TABLE IF EXISTS ng_ratings, ng_features, ng_analysis, ng_chunks, ng_works CASCADE")
        cur.execute(SCHEMA.read_text(encoding="utf8"))
    register_vector(conn)
    import numpy as np

    with conn, conn.cursor() as cur:
        for wid, (title, author, texts) in WORKS.items():
            cur.execute("INSERT INTO ng_works (work_id, title, author) VALUES (%s,%s,%s)", (wid, title, author))
            vecs = asyncio.run(emb.embed(texts))
            pos = 0
            for i, (t, v) in enumerate(zip(texts, vecs)):
                cur.execute(
                    "INSERT INTO ng_chunks VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (f"{wid}-{i}", wid, i, t, pos, pos + len(t), np.asarray(v, dtype=np.float32)),
                )
                pos += len(t)
        cur.executemany(
            "INSERT INTO ng_ratings VALUES (%s,%s,%s)",
            [("u1", "1", 5), ("u2", "1", 4), ("u1", "2", 3), ("u1", "3", 2)],
        )
    conn.close()
    d = NovelDB(dsn=DSN, embedder=emb, min_chars=0)  # 테스트 청크는 짧아서 길이 필터 끔
    yield d
    d.close()


def test_stats(db):
    s = db.stats()
    assert s["works"] == 3 and s["chunks"] == 6 and s["embedded_chunks"] == 6 and s["ratings"] == 4


def test_list_works_sorted_and_filtered(db):
    ws = db.list_works()
    assert [w["work_id"] for w in ws] == ["1", "2", "3"]
    assert ws[0]["avg_rating"] == 4.5 and ws[0]["rating_count"] == 2 and ws[0]["n_chunks"] == 2
    assert [w["work_id"] for w in db.list_works(q="austen")] == ["3"]
    assert [w["work_id"] for w in db.list_works(min_ratings=2)] == ["1"]
    assert [w["title"] for w in db.list_works(sort="title")] == ["Emma", "Moby Dick", "Sea Wolf"]


def test_get_work_and_chunk(db):
    w = db.get_work("1")
    assert w["title"] == "Moby Dick" and w["rating_histogram"] == {4: 1, 5: 1}
    assert db.get_work("nope") is None
    c = db.get_chunk("1", 1)
    assert c["chunk_id"] == "1-1" and c["start"] == len(WORKS["1"][2][0])


def test_similar_works_uses_chunk_means(db):
    sims = db.similar_works("1", limit=2)
    assert [s["work_id"] for s in sims] == ["2", "3"]  # 바다 이야기끼리 더 가깝다
    assert sims[0]["similarity"] > sims[1]["similarity"]
    assert db.similar_works("nope") is None


def test_search_chunks(db):
    hits = asyncio.run(db.search_chunks("whale ship sea captain", limit=3))
    assert hits[0]["work_id"] in {"1", "2"} and hits[0]["score"] >= hits[-1]["score"]
    assert {"title", "start", "end", "text"} <= hits[0].keys()
    only = asyncio.run(db.search_chunks("love", work_ids=["3"], limit=5))
    assert {h["work_id"] for h in only} == {"3"}


def test_search_skips_short_chunks(db):
    from dataset import api

    vec = asyncio.run(db.embedder.embed(["whale"]))[0]
    assert db.search_chunks_by_vector(vec, limit=10)
    assert db.search_chunks_by_vector(vec, limit=10, min_chars=1000) == []
    assert api.MIN_CHARS == 200


def test_search_works_groups_by_work(db):
    res = asyncio.run(db.search_works("village love marriage", limit=3, top_k=2))
    assert res[0]["work_id"] == "3" and res[0]["title"] == "Emma"
    assert len(res[0]["evidence"]) == 2 and res[0]["score"] >= res[-1]["score"]
    assert len({r["work_id"] for r in res}) == len(res)


def test_router(db):
    from fastapi.testclient import TestClient
    from fastapi import FastAPI

    from dataset import api

    api.configure(db)
    app = FastAPI()
    app.include_router(api.router)
    c = TestClient(app)
    assert c.get("/db/stats").json()["works"] == 3
    assert c.get("/db/works", params={"q": "moby"}).json()[0]["work_id"] == "1"
    assert c.get("/db/works/zzz").status_code == 404
    assert c.get("/db/works/1/similar").json()[0]["work_id"] == "2"
    r = c.post("/db/search", json={"query": "village love", "limit": 2}).json()
    assert r[0]["work_id"] == "3"
    r = c.post("/db/search/works", json={"query": "whale ship sea", "limit": 2}).json()
    assert {x["work_id"] for x in r} == {"1", "2"}
