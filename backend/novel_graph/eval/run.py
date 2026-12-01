"""평가 실행기.

retrieval: 기준 작품별 유사 작품 순위를 nDCG@5로 비교 (제안 방식 vs Baseline A)
qa:        질문별로 제안 방식과 Baseline B를 같은 조건으로 실행해 인용 정확도·응답시간 측정

사용 예:
  python -m novel_graph.eval.run retrieval --ratings books_ratings.csv --bases 219,42671
  python -m novel_graph.eval.run qa --questions questions.json --out result.json
"""
import argparse
import asyncio
import json
import statistics
import time
from typing import Optional

from pydantic import BaseModel

from .. import llm
from ..embeddings import LiteLLMEmbedder
from ..graph import build_graph
from ..postgres_repo import PostgresRepository
from ..repository import BASELINE_AXIS, AXES
from ..scoring import combine_scores
from .metrics import citation_scores, ndcg_at_k, percentile
from .relevance import cooccurrence_relevance, load_ratings_csv

JUDGE_SYSTEM = "주장과 원문 인용문을 보고, 인용문이 주장을 실제로 뒷받침하는지 판정하세요. 인용문에 없는 내용을 추측하지 마세요."


class Judgement(BaseModel):
    supported: bool


async def judge_support(claim: str, quote: str, model: Optional[str] = None) -> bool:
    res = await llm.chat_json(JUDGE_SYSTEM, f"주장: {claim}\n인용문: {quote}", Judgement, model)
    return res.supported


async def rank_works(repo, base: str, mode: str, weights: Optional[dict] = None, k: int = 5) -> list[str]:
    if mode == "baseline_a":
        per_axis = {"content": dict(await repo.similar_works(base, BASELINE_AXIS, 50))}
        weights = {"content": 1.0}
    else:
        per_axis = {a: dict(await repo.similar_works(base, a, 50)) for a in AXES}
        weights = weights or {}
    return [r["work_id"] for r in combine_scores(per_axis, weights, {base}, k)]


async def run_retrieval(repo, ratings, bases: list[str], min_support: int) -> dict:
    cand = set(await repo.list_work_ids())
    rows = []
    for b in bases:
        rel = cooccurrence_relevance(ratings, b, candidates=cand, min_support=min_support)
        if not rel:
            continue
        row = {"base": b, "judged": len(rel)}
        row["proposed"] = ndcg_at_k(await rank_works(repo, b, "proposed"), rel)
        row["baseline_a"] = ndcg_at_k(await rank_works(repo, b, "baseline_a"), rel)
        for a in AXES:
            row[f"axis_{a}"] = ndcg_at_k(await rank_works(repo, b, "proposed", {a: 1.0}), rel)
        rows.append(row)
    keys = [k for k in rows[0] if k not in ("base", "judged")] if rows else []
    mean = {k: statistics.mean(r[k] for r in rows) for k in keys}
    return {"per_base": rows, "mean_ndcg_at_5": mean, "n": len(rows)}


async def run_qa(repo, questions: list[dict], model: Optional[str], judge_model: Optional[str]) -> dict:
    out: dict = {}
    for mode in ("proposed", "baseline_b"):
        graph = build_graph(repo, model, mode)
        lat, supported, cited, total, details = [], 0, 0, 0, []
        for q in questions:
            query = q["question"] if not q.get("work") else f"{q['work']}: {q['question']}"
            t0 = time.perf_counter()
            res = await graph.ainvoke({"query": query})
            lat.append(time.perf_counter() - t0)
            cites = res.get("citations", [])
            flags = await asyncio.gather(*(judge_support(c["claim"], c["quote"], judge_model) for c in cites))
            supported += sum(flags)
            cited += len(cites)
            total += res.get("claims_total", 0)
            details.append({"question": query, "answer": res.get("answer"), "citations": cites, "supported": flags})
        out[mode] = {
            **citation_scores(supported, cited, total),
            "latency_median": percentile(lat, 50),
            "latency_p95": percentile(lat, 95),
            "details": details,
        }
    return out


async def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--ratings", required=True)
    r.add_argument("--bases", required=True, help="쉼표로 구분한 기준 작품 work_id")
    r.add_argument("--min-support", type=int, default=20)
    q = sub.add_parser("qa")
    q.add_argument("--questions", required=True, help='[{"work": "제목", "question": "..."}]')
    q.add_argument("--model")
    q.add_argument("--judge-model")
    for s in (r, q):
        s.add_argument("--out")
    a = p.parse_args()

    repo = PostgresRepository(embedder=LiteLLMEmbedder())
    if a.cmd == "retrieval":
        result = await run_retrieval(repo, load_ratings_csv(a.ratings), a.bases.split(","), a.min_support)
    else:
        with open(a.questions, encoding="utf8") as f:
            result = await run_qa(repo, json.load(f), a.model, a.judge_model)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
