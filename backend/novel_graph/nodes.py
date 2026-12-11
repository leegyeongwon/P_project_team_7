import asyncio
import json
import logging
import math
from typing import Any, Optional, Union

from langgraph.types import Send
from pydantic import BaseModel

from .citations import verify_claims
from .llm import chat_json, chat_text
from .prompts import EXPLAIN, GENERAL, GROUNDED, LLM_PARAM_KEYS, ROUTER, LoadedPrompt, load
from .repository import AXES, BASELINE_AXIS, Chunk, NovelRepository, WorkFilter
from .config import SIM_CANDIDATES, TEXT_CHUNK_WEIGHT
from .scoring import baseline_ranges, blend_z, combine_scores
from .state import GraphState, RouterDecision

log = logging.getLogger(__name__)

# 시스템 프롬프트, 노드별 모델·토큰 설정, CONFIDENCE_THRESHOLD·CHUNK_K는 Langfuse에서 관리한다 (prompts.py 참고)
TOP_K = 5
MIN_CHUNKS_PER_WORK = 2  # 작품이 여러 개일 때 작품마다 최소로 회수할 청크 수
NL = chr(10)
UNVERIFIABLE = "제공된 원문에서 근거를 확인할 수 없습니다."


TEXT_AXES = ("content", "narrative")  # 문장 설명으로는 문체를 비교할 수 없음
# 작품 설명 글·유사도 축의 한국어 이름
LABELS = {"narrative": "서사", "content": "내용", "mood": "분위기", "style": "문체"}


def axis_ranks(per_axis: dict[str, dict[str, float]], exclude: set[str]) -> tuple[dict[str, dict[str, int]], int]:
    """축마다 후보 작품의 유사도 순위(1부터)와 후보 수. 종합 점수(0~1)는 상위권이 모두 0.9대로 몰려 차이가 안 보이므로
    표시와 설명에는 축별 순위를 쓴다."""
    ranks: dict[str, dict[str, int]] = {}
    total = 0
    for axis, sims in per_axis.items():
        order = sorted((w for w in sims if w not in exclude), key=lambda w: sims[w], reverse=True)
        ranks[axis] = {w: i for i, w in enumerate(order, 1)}
        total = max(total, len(order))
    return ranks, total


def profile_text(profile: dict[str, str]) -> str:
    return NL.join(f"{LABELS[k]}: {v}" for k, v in profile.items())


async def text_similarities(repo: NovelRepository, text: str, axis: str) -> dict[str, float]:
    """문장 설명과 작품의 유사도. 분석 서술 벡터(내용/서사)와 원문 청크 평균 벡터를 각각 표준화해 결합."""
    sims = dict(await repo.works_by_text(text, axis, SIM_CANDIDATES))
    chunk = dict(await repo.works_by_text(text, BASELINE_AXIS, SIM_CANDIDATES))
    return blend_z({axis: sims, BASELINE_AXIS: chunk}, {axis: 1.0 - TEXT_CHUNK_WEIGHT, BASELINE_AXIS: TEXT_CHUNK_WEIGHT})


def chunks_per_work(chunk_k: int, n_works: int) -> int:
    """전체 청크 예산을 작품 수로 나눈다. 작품마다 최소 MIN_CHUNKS_PER_WORK개."""
    if n_works <= 1:
        return chunk_k
    return max(MIN_CHUNKS_PER_WORK, math.ceil(chunk_k / n_works))


def _quote_titles(titles: list[str]) -> str:
    return ", ".join(f"'{t}'" for t in titles)


class Claim(BaseModel):
    claim: str
    chunk_id: str
    quote: str


class GroundedAnswer(BaseModel):
    answer: str
    claims: list[Claim] = []


class Reason(BaseModel):
    work_id: str
    reason: str


class Explanations(BaseModel):
    items: list[Reason] = []


def make_nodes(repo: NovelRepository, model: Optional[str] = None, mode: str = "proposed"):
    """mode: proposed(기본) | baseline_a(청크 평균 내용 벡터 검색) | baseline_b(원문 청크만 RAG)
    model을 주면 모든 노드가 그 모델을 쓴다(평가용). 없으면 노드별 프롬프트 config의 model을 쓴다."""

    def llm_args(p: LoadedPrompt) -> dict[str, Any]:
        params = {k: p.config[k] for k in LLM_PARAM_KEYS if p.config.get(k) is not None}
        if model:
            return {"model": model, "params": params}
        return {"model": p.config.get("model"), "fallbacks": p.config.get("fallbacks"), "params": params}

    # --- Router ---
    async def route(state: GraphState) -> GraphState:
        p = await load(ROUTER)
        turns = int(p.config.get("history_turns", 4))
        limit = int(p.config.get("history_chars", 400))
        history = state.get("history", [])[-turns:] if turns > 0 else []
        try:
            ctx = "\n".join(f"{m['role']}: {m['content'][:limit]}" for m in history)
            d = await chat_json(p.text, f"대화:\n{ctx}\n\n질문: {state['query']}", RouterDecision, **llm_args(p))
        except Exception as e:
            return {"error": str(e)}
        return {"decision": d, "confidence_threshold": float(p.config["confidence_threshold"])}

    def after_route(state: GraphState) -> str:
        d = state.get("decision")
        if state.get("error") or d is None:
            return "fail"
        if d.clarify or d.confidence < state.get("confidence_threshold", 0.5):
            return "clarify"
        if d.intent == "search":
            return "search"
        return "resolve"

    async def clarify(state: GraphState) -> GraphState:
        d = state["decision"]
        return {"answer": d.clarify or "어떤 작품이나 기준을 원하시는지 조금 더 구체적으로 알려주세요."}

    async def fail(state: GraphState) -> GraphState:
        return {
            "answer": "요청을 처리하지 못했습니다. 잠시 후 다시 시도해 주세요.",
            "error": state.get("error", "unknown"),
        }

    # --- 질문에 나온 작품 찾기 → 작품별 노드로 분기 ---
    async def resolve(state: GraphState) -> GraphState:
        resolved: list[dict] = []
        missing: list[str] = []
        seen: set[str] = set()
        for t in state["decision"].titles:
            w = await repo.find_work(t)
            if w is None:
                missing.append(t)
            elif w.work_id not in seen:
                seen.add(w.work_id)
                resolved.append({"work_id": w.work_id, "title": w.title, "author": w.author,
                                 "avg_rating": w.avg_rating, "rating_count": w.rating_count})
        return {"resolved": resolved, "missing": missing}

    def after_resolve(state: GraphState) -> Union[str, list[Send]]:
        d = state["decision"]
        works = state.get("resolved", [])
        missing = state.get("missing", [])
        base = {"query": state["query"], "decision": d}
        if d.intent == "recommend":
            if works:
                return [Send("work_sims", {**base, "work": w, "order": i}) for i, w in enumerate(works)]
            return "recommend_text" if d.description else "not_found"
        if d.intent == "grounded":
            if works:
                return [Send("retrieve", {**base, "work": w, "order": i, "n": len(works)}) for i, w in enumerate(works)]
            if missing:
                return "not_found"
            return [Send("retrieve", {**base, "work": None, "order": 0, "n": 1})]
        # general: 작품 정보를 작품별로 모은 뒤 답변 (작품이 없으면 바로 답변)
        if works:
            return [Send("work_info", {**base, "work": w, "order": i}) for i, w in enumerate(works)]
        return "general_answer"

    async def not_found(state: GraphState) -> GraphState:
        d = state["decision"]
        missing = state.get("missing", [])
        if d.intent == "recommend":
            if missing:
                return {"answer": f"기준이 될 작품을 찾지 못했습니다: {_quote_titles(missing)}. 작품 제목을 확인해 주세요."}
            return {"answer": "기준이 될 작품을 찾지 못했습니다. 작품 제목을 알려주세요."}
        return {"answer": f"해당 작품을 찾지 못했습니다: {_quote_titles(missing)}. 작품 제목을 확인해 주세요."}

    def _missing_note(state: GraphState) -> str:
        missing = state.get("missing", [])
        return f"({_quote_titles(missing)}은(는) 찾지 못해 제외했습니다.)" + NL if missing else ""

    def _parts(state: GraphState) -> list[dict]:
        return sorted(state.get("parts", []), key=lambda p: p["order"])

    # --- 일반 문답 ---
    async def work_info(s: dict) -> GraphState:
        w = s["work"]
        info = {k: w[k] for k in ("title", "author", "avg_rating", "rating_count")}
        info["analysis"] = await repo.get_analysis(w["work_id"])
        profile = await repo.get_profile(w["work_id"])
        if profile:  # 비교·추천 이유 질문에 쓰는 서사·내용·분위기·문체 설명
            info["설명"] = {LABELS[k]: v for k, v in profile.items()}
        return {"parts": [{"order": s["order"], "info": info}]}

    async def general_answer(state: GraphState) -> GraphState:
        infos = [p["info"] for p in _parts(state)]
        if not infos:
            info = "없음"
        elif len(infos) == 1:
            info = json.dumps(infos[0], ensure_ascii=False)
        else:
            info = json.dumps(infos, ensure_ascii=False)
        p = await load(GENERAL)
        try:
            ans = await chat_text(p.text, f"작품 정보:\n{info}\n\n질문: {state['query']}", **llm_args(p))
        except Exception as e:
            return {"error": str(e), "answer": "답변을 생성하지 못했습니다."}
        return {"answer": _missing_note(state) + ans}

    # --- 조건 검색 ---
    async def search(state: GraphState) -> GraphState:
        d = state["decision"]
        flt = WorkFilter(
            keyword=d.keyword,
            min_rating=d.min_rating,
            min_rating_count=d.min_rating_count,
            order_by=d.order_by,
        )
        works = await repo.search_works(flt, TOP_K)
        items = [
            {
                "work_id": w.work_id,
                "title": w.title,
                "avg_rating": w.avg_rating,
                "rating_count": w.rating_count,
            }
            for w in works
        ]
        lines = []
        for i, w in enumerate(items, 1):
            extra = f" (평점 {w['avg_rating']:.2f}, {w['rating_count']}건)" if w["avg_rating"] else ""
            lines.append(f"{i}. {w['title']}{extra}")
        return {"works": items, "answer": "\n".join(lines) or "조건에 맞는 작품이 없습니다."}

    # --- 다차원 추천 ---
    async def work_sims(s: dict) -> GraphState:
        """기준 작품 하나에 대한 축별 유사도."""
        wid = s["work"]["work_id"]
        if mode == "baseline_a":
            per_axis = {"content": dict(await repo.similar_works(wid, BASELINE_AXIS, SIM_CANDIDATES))}
        else:
            per_axis = {a: dict(await repo.similar_works(wid, a, SIM_CANDIDATES)) for a in AXES}
        profile = await repo.get_profile(wid) if mode == "proposed" else {}
        return {"parts": [{"order": s["order"], "work": s["work"], "per_axis": per_axis, "profile": profile}]}

    async def _pair_ranges() -> Optional[dict[str, tuple[float, float]]]:
        """점수 기준: 전체 작품 쌍 유사도 분포 (scoring.combine_scores 참고). 구하지 못하면 후보 안 상대 위치로 점수를 매김."""
        try:
            ranges = await repo.pair_ranges()
        except Exception as e:
            log.warning("작품 쌍 유사도 기준을 구하지 못해 후보 안 상대 점수를 씁니다: %s", e)
            return None
        return baseline_ranges(ranges) if mode == "baseline_a" else ranges

    async def recommend_merge(state: GraphState) -> GraphState:
        """기준 작품이 여러 개면 축마다 유사도를 평균 내고, 기준 작품들은 결과에서 뺀다."""
        d = state["decision"]
        parts = _parts(state)
        per_axis: dict[str, dict[str, float]] = {}
        for axis in parts[0]["per_axis"]:
            maps = [p["per_axis"][axis] for p in parts]
            common = set(maps[0]).intersection(*maps[1:]) if maps else set()
            per_axis[axis] = {wid: sum(m[wid] for m in maps) / len(maps) for wid in common}
        weights = {"content": 1.0} if mode == "baseline_a" else d.weights
        exclude = {p["work"]["work_id"] for p in parts}
        ranked = combine_scores(per_axis, weights, exclude, TOP_K, await _pair_ranges())
        header = f"{_quote_titles([p['work']['title'] for p in parts])}와(과) 유사한 작품:"
        basis = NL.join(f"<{p['work']['title']}>{NL}{profile_text(p['profile'])}" for p in parts if p.get("profile"))
        out = await _recommend_answer(ranked, header, per_axis, exclude, basis and f"[기준 작품]{NL}{basis}", state["query"])
        out["answer"] = _missing_note(state) + out["answer"]
        return out

    async def recommend_text(state: GraphState) -> GraphState:
        d = state["decision"]
        try:
            if mode == "baseline_a":
                per_axis = {"content": dict(await repo.works_by_text(d.description, BASELINE_AXIS, SIM_CANDIDATES))}
                weights = {"content": 1.0}
            else:
                per_axis = {a: await text_similarities(repo, d.description, a) for a in TEXT_AXES}
                weights = {a: w for a, w in d.weights.items() if a in TEXT_AXES}
        except Exception as e:  # 질의 임베딩 실패
            return {"error": str(e), "answer": "설명으로 작품을 찾지 못했습니다. 잠시 후 다시 시도해 주세요."}
        ranked = combine_scores(per_axis, weights, set(), TOP_K)
        if mode != "baseline_a":
            # 축별 값이 표준화 점수(z)이므로 표시용 축 점수는 표준정규 누적분포(0~1)로 바꾼다
            for r in ranked:
                r["axis_scores"] = {a: 0.5 * (1.0 + math.erf(per_axis[a][r["work_id"]] / math.sqrt(2.0))) for a in r["axis_scores"]}
        out = await _recommend_answer(ranked, f"'{d.description}' 설명과 비슷한 작품:", per_axis, set(),
                                      f"[사용자가 원하는 작품]{NL}{d.description}", state["query"])
        out["answer"] = _missing_note(state) + out["answer"]
        return out

    async def _recommend_answer(
        ranked: list[dict], header: str, per_axis: dict[str, dict[str, float]], exclude: set[str], basis: str, query: str
    ) -> GraphState:
        if not ranked:
            return {"answer": "유사 작품을 계산할 수 있는 특징 데이터가 없습니다."}
        titles = {w.work_id: w.title for w in await repo.get_works([r["work_id"] for r in ranked])}
        ranks, total = axis_ranks(per_axis, exclude)
        items = [
            {
                "work_id": r["work_id"],
                "title": titles.get(r["work_id"], r["work_id"]),
                "score": r["score"],
                "axis_scores": r["axis_scores"],
                "axis_ranks": {a: ranks[a][r["work_id"]] for a in r["axis_scores"] if r["work_id"] in ranks.get(a, {})},
            }
            for r in ranked
        ]
        reasons = await _explain(items, total, basis, query)
        lines = []
        for i, w in enumerate(items, 1):
            rank_txt = " · ".join(f"{LABELS[a]} {n}위" for a, n in w["axis_ranks"].items())
            lines.append(f"{i}. {w['title']}" + (f" — {rank_txt}" if rank_txt else ""))
            if reasons.get(w["work_id"]):
                w["reason"] = reasons[w["work_id"]]
                lines.append(f"   {w['reason']}")
        if total:
            lines.append(f"(측면별 순위: 후보 {total}편 중 기준과 닮은 순서)")
        return {"works": items, "answer": header + NL + NL.join(lines)}

    async def _explain(items: list[dict], total: int, basis: str, query: str) -> dict[str, str]:
        """상위 추천 작품마다 기준과 닮은 점을 설명 글(서사·내용·분위기·문체)로 한두 문장 쓴다. 실패하면 이유 없이 목록만."""
        if mode != "proposed" or not basis:
            return {}
        p = await load(EXPLAIN)
        top = items[: int(p.config.get("top_n", 3))]
        if not top:
            return {}
        profiles = await asyncio.gather(*(repo.get_profile(w["work_id"]) for w in top))
        blocks = []
        for w, prof in zip(top, profiles):
            rank_txt = ", ".join(f"{LABELS[a]} {n}위" for a, n in w["axis_ranks"].items())
            blocks.append(f"<work_id={w['work_id']} {w['title']}> 측면별 유사도 순위(후보 {total}편): {rank_txt}{NL}{profile_text(prof) or '설명 없음'}")
        user = f"{basis}{NL}{NL}[추천 작품]{NL}{(NL + NL).join(blocks)}{NL}{NL}질문: {query}"
        try:
            res = await chat_json(p.text, user, Explanations, **llm_args(p))
        except Exception:
            return {}
        ids = {w["work_id"] for w in top}
        return {r.work_id: r.reason.strip() for r in res.items if r.work_id in ids and r.reason.strip()}

    # --- 근거 질의 ---
    async def retrieve(s: dict) -> GraphState:
        """작품 하나(또는 작품 지정 없음)에서 질문과 관련된 원문 청크를 회수한다."""
        d: RouterDecision = s["decision"]
        p = await load(GROUNDED)
        k = chunks_per_work(int(p.config["chunk_k"]), s["n"])
        w = s["work"]
        query = d.search_query or s["query"]
        try:
            # hybrid: 원문 장면 질의(search_query)와 원래 질문의 단어로 키워드(BM25) 검색을 함께 한다
            kw = f"{query} {s['query']}" if p.config.get("hybrid") else None
            chunks: list[Chunk] = await repo.search_chunks(query, [w["work_id"]] if w else None, k, kw)
        except Exception as e:
            return {"parts": [{"order": s["order"], "work": w, "chunks": [], "analysis": "", "error": str(e)}]}
        analysis = ""
        if w and mode != "baseline_b":
            analysis = await repo.get_analysis(w["work_id"]) or ""
        return {"parts": [{"order": s["order"], "work": w, "chunks": chunks, "analysis": analysis}]}

    async def grounded_answer(state: GraphState) -> GraphState:
        parts = _parts(state)
        chunks: list[Chunk] = [c for p in parts for c in p["chunks"]]
        if not chunks:
            err = next((p["error"] for p in parts if p.get("error")), None)
            return {"answer": UNVERIFIABLE, "citations": [], **({"error": err} if err else {})}
        by_id = {c.chunk_id: c for c in chunks}
        analyses = [
            f"<{p['work']['title']}>\n{p['analysis']}" if len(parts) > 1 else p["analysis"]
            for p in parts if p.get("analysis")
        ]
        src = "\n".join(
            f'<source chunk_id="{c.chunk_id}" work_id="{c.work_id}">\n{c.text}\n</source>'
            for c in chunks
        )
        user = f"[작품 분석]\n{NL.join(analyses) or '없음'}\n\n[원문]\n{src}\n\n질문: {state['query']}"
        p = await load(GROUNDED)
        try:
            res = await chat_json(p.text, user, GroundedAnswer, **llm_args(p))
        except Exception as e:
            return {"error": str(e), "answer": "답변을 생성하지 못했습니다."}
        cites = verify_claims([c.model_dump() for c in res.claims], by_id)
        if not cites:
            return {"answer": UNVERIFIABLE, "citations": [], "claims_total": len(res.claims)}
        # 답변은 원문 인용으로 검증된 주장만으로 구성한다(검증되지 않은 서술은 포함하지 않음)
        lines = [f"- {c['claim']} [{i}]" for i, c in enumerate(cites, 1)]
        dropped = len(res.claims) - len(cites)
        if dropped > 0:
            lines.append(f"(근거를 확인하지 못한 {dropped}개 주장은 제외했습니다.)")
        return {"answer": _missing_note(state) + NL.join(lines), "citations": cites, "claims_total": len(res.claims)}

    return {
        "route": route,
        "after_route": after_route,
        "clarify": clarify,
        "fail": fail,
        "search": search,
        "resolve": resolve,
        "after_resolve": after_resolve,
        "not_found": not_found,
        "work_info": work_info,
        "general_answer": general_answer,
        "work_sims": work_sims,
        "recommend_merge": recommend_merge,
        "recommend_text": recommend_text,
        "retrieve": retrieve,
        "grounded_answer": grounded_answer,
    }
