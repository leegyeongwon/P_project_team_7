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
from ..config import SIM_CANDIDATES
from ..nodes import text_similarities
from ..scoring import combine_scores
from .judge import judge_answer, summarize
from .metrics import citation_scores, ndcg_at_k, percentile
from .runlog import append_log, build_run_meta
from .relevance import cooccurrence_relevance, load_ratings_csv

JUDGE_SYSTEM = "주장과 원문 인용문을 보고, 인용문이 주장을 실제로 뒷받침하는지 판정하세요. 인용문에 없는 내용을 추측하지 마세요."


class Judgement(BaseModel):
    supported: bool


RELEVANCE_SYSTEM = (
    "질문과 답변을 보고 답변이 질문에 얼마나 적합한지 1~5점으로 채점하세요. "
    "5=질문에 정확히 답하고 근거가 충분, 3=부분적으로 답함, 1=관련 없거나 답변 거절(근거 부족 안내 포함). "
    "원문을 직접 확인할 수 없으므로 질문과의 관련성과 구체성만 판단하세요."
)


class Relevance(BaseModel):
    score: int


async def judge_relevance(question: str, answer: str, model: Optional[str] = None) -> int:
    res = await llm.chat_json(RELEVANCE_SYSTEM, f"질문: {question}" + chr(10) + f"답변: {answer}", Relevance, model)
    return max(1, min(5, res.score))


async def judge_support(claim: str, quote: str, model: Optional[str] = None) -> bool:
    res = await llm.chat_json(JUDGE_SYSTEM, f"주장: {claim}\n인용문: {quote}", Judgement, model)
    return res.supported


async def rank_works(repo, base: str, mode: str, weights: Optional[dict] = None, k: int = 5) -> list[str]:
    if mode == "baseline_a":
        per_axis = {"content": dict(await repo.similar_works(base, BASELINE_AXIS, SIM_CANDIDATES))}
        weights = {"content": 1.0}
    else:
        per_axis = {a: dict(await repo.similar_works(base, a, SIM_CANDIDATES)) for a in AXES}
        weights = weights or {}
    # 서비스와 같은 순위: 전체 작품 쌍 기준 점수 (축이 하나면 순서는 같음)
    ranges = await repo.pair_ranges() if mode != "baseline_a" else None
    return [r["work_id"] for r in combine_scores(per_axis, weights, {base}, k, ranges)]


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


async def run_queries(repo, path: str, split: Optional[str], base_only: bool = False) -> dict:
    """평가 질의셋(retrieval_queries.json) 실행. base가 있으면 기준 작품 유사도, 없으면 질의 문장 임베딩과 비교."""
    with open(path, encoding="utf8") as f:
        items = json.load(f)["queries"]
    cache: dict[str, Optional[str]] = {}

    async def wid(title: str) -> Optional[str]:
        if title not in cache:
            w = await repo.find_work(title)
            cache[title] = w.work_id if w else None
        return cache[title]

    rows, skipped = [], []
    for it in items:
        if split and it["split"] != split:
            continue
        rel = {}
        for r in it["relevant"]:
            i = await wid(r["title"])
            if i:
                rel[i] = r["grade"]
        if not rel:
            continue
        ax = it["axis"]
        if "base" in it:
            b = await wid(it["base"])
            if not b:
                continue
            prop = await rank_works(repo, b, "proposed", {ax: 1.0})
            base_a = await rank_works(repo, b, "baseline_a")
        elif base_only:
            skipped.append({"id": it["id"], "reason": "base_only"})
            continue
        else:
            try:
                hybrid = await text_similarities(repo, it["query"], ax)
                ba = dict(await repo.works_by_text(it["query"], BASELINE_AXIS, SIM_CANDIDATES))
            except Exception as e:  # 임베딩 호출 실패 시 해당 질의는 건너뛴다
                skipped.append({"id": it["id"], "reason": str(e)[:120]})
                continue
            # 제안 방식: 분석 서술 벡터(내용/서사)와 원문 청크 평균 벡터를 표준화해 결합 (nodes.text_similarities)
            prop = [r["work_id"] for r in combine_scores({ax: hybrid}, {ax: 1.0}, set(), 5)]
            base_a = [r["work_id"] for r in combine_scores({"content": ba}, {"content": 1.0}, set(), 5)]
        rows.append({"id": it["id"], "axis": ax, "split": it["split"], "proposed": ndcg_at_k(prop, rel), "baseline_a": ndcg_at_k(base_a, rel)})
    summary = {}
    for key in ("style", "content", "narrative", "all"):
        sel = [r for r in rows if key == "all" or r["axis"] == key]
        if sel:
            summary[key] = {"n": len(sel), "proposed": statistics.mean(r["proposed"] for r in sel), "baseline_a": statistics.mean(r["baseline_a"] for r in sel)}
    return {"per_query": rows, "skipped": skipped, "mean_ndcg_at_5": summary, "split": split}


QA_RETRIES = 3
QA_RETRY_WAIT = 65.0  # 분당 호출 한도가 풀리기를 기다리는 시간(초)


async def _ask_with_retry(graph, query: str) -> tuple[dict, float]:
    """그래프 노드는 LLM 호출 실패를 error에 남기고 '답할 수 없음'으로 끝내므로, 그대로 채점하면 오답으로 섞인다.
    error가 있으면 기다렸다가 다시 묻고, 끝내 실패하면 error가 든 결과를 돌려준다."""
    for attempt in range(QA_RETRIES + 1):
        t0 = time.perf_counter()
        res = await graph.ainvoke({"query": query})
        dt = time.perf_counter() - t0
        if not res.get("error") or attempt == QA_RETRIES:
            return res, dt
        await asyncio.sleep(QA_RETRY_WAIT)
    return res, dt


async def run_qa(repo, questions: list[dict], model: Optional[str], judge_model: Optional[str], judge_samples: int = 2) -> dict:
    """질문마다 제안 방식과 Baseline B를 같은 조건으로 실행.

    질문에 정답 요점(key_points)이 있으면 항목별 채점(judge.py: 정확성·완전성·질문 대응 → 적합성),
    없으면 질문·답변만 보는 1~5점 채점(judge_relevance)을 쓴다."""
    out: dict = {}
    for mode in ("proposed", "baseline_b"):
        graph = build_graph(repo, model, mode)
        lat, supported, cited, total, details, rel, rubric, errors = [], 0, 0, 0, [], [], [], []
        by_cat: dict[str, list[dict]] = {}
        for q in questions:
            query = q["question"] if not q.get("work") else f"{q['work']}: {q['question']}"
            res, dt = await _ask_with_retry(graph, query)
            if res.get("error"):  # 호출 한도 등으로 끝내 실패한 질문은 점수에서 빼고 따로 센다
                errors.append({"id": q.get("id"), "question": query, "error": str(res["error"])[:300]})
                continue
            lat.append(dt)
            cites = res.get("citations", [])
            flags = await asyncio.gather(*(judge_support(c["claim"], c["quote"], judge_model) for c in cites))
            supported += sum(flags)
            cited += len(cites)
            total += res.get("claims_total", 0)
            row = {"id": q.get("id"), "question": query, "answer": res.get("answer"), "citations": cites, "supported": flags}
            if q.get("key_points"):
                j = await judge_answer(q["question"], res.get("answer", ""), cites, q, judge_model, judge_samples)
                rubric.append(j)
                by_cat.setdefault(q.get("category", "-"), []).append(j)
                row["judge"] = j
                score = j["relevance"]
            else:
                score = await judge_relevance(query, res.get("answer", ""), judge_model)
            rel.append(score)
            row["relevance"] = score
            details.append(row)
        out[mode] = {
            **citation_scores(supported, cited, total),
            "relevance_mean": statistics.mean(rel) if rel else None,
            "rubric": summarize(rubric) if rubric else None,
            "rubric_by_category": {k: summarize(v) for k, v in by_cat.items()},
            "latency_median": percentile(lat, 50),
            "latency_p95": percentile(lat, 95),
            "failed": errors,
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
    qs = sub.add_parser("queries")
    qs.add_argument("--file", required=True)
    qs.add_argument("--split", choices=["dev", "final"])
    qs.add_argument("--base-only", action="store_true", help="기준 작품이 있는 질의만 실행(임베딩 호출 없음)")
    q = sub.add_parser("qa")
    q.add_argument("--questions", required=True, help='[{"work": "제목", "question": "..."}]')
    q.add_argument("--model")
    q.add_argument("--judge-model")
    q.add_argument("--judge-samples", type=int, default=2, help="정답 요점 채점 반복 횟수(평균)")
    q.add_argument("--split", choices=["dev", "final"])
    q.add_argument("--limit", type=int, help="앞에서부터 N개 질문만 실행")
    for s in (r, q, qs):
        s.add_argument("--out")
    for s_ in (r, q, qs):
        s_.add_argument("--log", help="실행 조건과 결과 요약을 누적할 JSONL 경로")
    a = p.parse_args()

    repo = PostgresRepository(embedder=LiteLLMEmbedder())
    if a.cmd == "retrieval":
        result = await run_retrieval(repo, load_ratings_csv(a.ratings), a.bases.split(","), a.min_support)
    elif a.cmd == "queries":
        result = await run_queries(repo, a.file, a.split, a.base_only)
    else:
        with open(a.questions, encoding="utf8") as f:
            data = json.load(f)
        qs_ = data["questions"] if isinstance(data, dict) else data
        if a.split:
            qs_ = [x for x in qs_ if x.get("split") == a.split]
        if a.limit:
            qs_ = qs_[: a.limit]
        result = await run_qa(repo, qs_, a.model, a.judge_model, a.judge_samples)
    meta = await build_run_meta(repo, a.cmd, {k: v for k, v in vars(a).items() if k not in ("out", "log")})
    result = {"meta": meta, **result}
    if a.log:
        append_log(a.log, meta, {k: v for k, v in result.items() if k != "meta"})
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if a.out:
        with open(a.out, "w", encoding="utf8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
