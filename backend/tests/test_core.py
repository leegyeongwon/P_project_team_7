import pytest
import asyncio

import numpy as np

from novel_graph import nodes
from novel_graph.analysis import make_segments, merge_characters, SegCharacter
from novel_graph.citations import quote_in_chunk, verify_claims
from novel_graph.embeddings import HashingEmbedder
from novel_graph.eval.metrics import citation_scores, ndcg_at_k, percentile
from novel_graph.eval.relevance import cooccurrence_relevance
from novel_graph.graph import build_graph
from novel_graph.memory_repo import InMemoryRepository, normalize_title
from novel_graph.repository import Chunk, Features, Work, WorkAnalysis
from novel_graph.scoring import (
    apply_display_scores,
    axis_pair_ranges,
    blend_z,
    calibrated,
    combine_scores,
    normalize_weights,
    pair_range,
    to_unit,
)
from novel_graph.state import RouterDecision
from novel_graph.style import (
    FUNCTION_WORDS,
    STAT_DIM,
    STYLE_DIM,
    StyleNorm,
    compute_style_stats,
    function_word_freqs,
    style_similarities,
)


def run(coro):
    return asyncio.run(coro)


def test_to_unit_and_weights():
    assert to_unit(1) == 1 and to_unit(-1) == 0 and to_unit(0) == 0.5
    assert normalize_weights({"style": -1, "content": 0}, {"style", "content"}) == {"style": 0.5, "content": 0.5}
    w = normalize_weights({"style": 1, "content": 1, "narrative": 2}, {"style", "narrative"})
    assert abs(sum(w.values()) - 1) < 1e-9 and w["narrative"] > w["style"]


def test_combine_scores_excludes_and_renormalizes():
    per = {"style": {"a": 1.0, "b": 0.0, "c": 0.5}, "content": {"a": 0.5, "c": 0.1}, "narrative": {}}
    r = combine_scores(per, {"style": 1, "content": 1}, {"b"}, 5)
    assert [x["work_id"] for x in r] == ["a", "c"]
    assert r[0]["axis_scores"] == {"style": 1.0, "content": 0.75}
    assert 0.5 < r[0]["score"] < 1 and 0 < r[1]["score"] < 0.5


def test_combine_scores_standardizes_axes():
    # 문체 축은 값이 넓게 퍼져 있고 내용 축은 좁게 몰려 있어도, 표준화 후에는 두 축이 같은 비중을 가진다
    # (s+1)/2 평균이면 a가 1위지만(문체 차이가 지배), 표준화하면 내용 축 차이도 같은 비중이라 b가 1위
    per = {
        "style": {"a": 0.30, "b": 0.20, "c": -0.50},
        "content": {"a": 0.80, "b": 0.86, "c": 0.83},
    }
    r = combine_scores(per, {"style": 1, "content": 1}, set(), 3)
    assert [x["work_id"] for x in r] == ["b", "a", "c"]
    single = combine_scores({"content": {"x": 0.3}}, {}, set(), 5)
    assert single[0]["score"] == 0.5  # 후보가 하나면 z=0


def test_display_scores_use_pair_ranges():
    # 상위 작품의 종합 점수가 후보 안 상대 위치(1 근처)가 아니라 전체 작품 쌍 기준 값이 되고, 순위는 그대로
    assert pair_range([0.0, 0.5, 1.0]) is not None and pair_range([0.3, 0.3, 0.3]) is None
    assert calibrated(0.45, (0.4, 0.9)) == pytest.approx(0.1) and calibrated(0.95, (0.4, 0.9)) == 1.0
    per = {"style": {"a": 0.9, "b": 0.1, "c": -0.5}, "content": {"a": 0.60, "b": 0.58, "c": 0.45}}
    ranked = combine_scores(per, {}, set(), 3)
    assert ranked[0]["score"] > 0.8
    out = apply_display_scores(ranked, per, {}, {"style": (-0.8, 1.0), "content": (0.4, 0.8)})
    assert [r["work_id"] for r in out] == ["a", "b", "c"]
    assert out[0]["axis_scores"]["content"] == pytest.approx(0.5)
    assert out[0]["score"] == pytest.approx((calibrated(0.9, (-0.8, 1.0)) + 0.5) / 2)
    # ranges를 주면 combine_scores가 그 점수로 순위를 매긴다 (표시 점수와 순서가 일치)
    ranges = {"style": (-0.8, 1.0), "content": (0.4, 0.8)}
    per2 = {"style": {"p": 0.9, "q": 0.95}, "content": {"p": 0.75, "q": 0.41}, "narrative": {}}
    ranked2 = combine_scores(per2, {}, set(), 2, ranges)
    assert [r["score"] for r in ranked2] == sorted((r["score"] for r in ranked2), reverse=True)
    assert ranked2[0]["work_id"] == "p" and ranked2[0]["score"] < 1
    # 사용하는 축에 범위가 하나라도 없으면 후보 안 상대 점수 그대로
    assert combine_scores(per2 | {"narrative": {"p": 0.5, "q": 0.6}}, {}, set(), 2, ranges)[0]["score"] == combine_scores(
        per2 | {"narrative": {"p": 0.5, "q": 0.6}}, {}, set(), 2)[0]["score"]
    # 기준 범위가 없는 축만 있으면 기존 점수를 그대로 둔다
    kept = combine_scores({"narrative": {"x": 0.7, "y": 0.6}}, {}, set(), 2)
    before = [dict(r) for r in kept]
    assert apply_display_scores(kept, {"narrative": {"x": 0.7, "y": 0.6}}, {}, {"content": (0, 1)}) == before


def test_axis_pair_ranges():
    vecs = {"content": {"a": [1, 0], "b": [0.8, 0.6], "c": [0, 1]}}
    r = axis_pair_ranges(vecs, {})
    assert set(r) == {"content"} and 0 <= r["content"][0] < r["content"][1] <= 0.81


def test_blend_z():
    out = blend_z({"content": {"a": 0.9, "b": 0.1}, "chunk_mean": {"a": 0.4, "b": 0.2, "c": 0.3}}, {"content": 0.5, "chunk_mean": 0.5})
    assert set(out) == {"a", "b", "c"}
    assert out["a"] > out["b"]
    assert abs(out["c"]) < 1e-9  # chunk_mean에만 있고 평균값


def test_citation_verification():
    c = Chunk("w", "c1", 0, "It is a truth  universally acknowledged,\nthat a single man", 0, 50)
    assert quote_in_chunk("a truth universally acknowledged", c)
    assert not quote_in_chunk("short", c)
    out = verify_claims(
        [{"claim": "x", "chunk_id": "c1", "quote": "a truth universally acknowledged"}, {"claim": "y", "chunk_id": "c1", "quote": "not in the source text at all"}],
        {"c1": c},
    )
    assert len(out) == 1 and out[0]["start"] == 0


def test_style_stats_and_norm():
    text = '"Hello there," she said. "How are you?" He did not answer! The night was long, dark, and cold.\n\n' * 20
    s = compute_style_stats(text)
    assert len(s) == STYLE_DIM and s[3] > 0.1 and s[0] > 0
    assert compute_style_stats("") == [0.0] * STYLE_DIM
    n = StyleNorm.fit([s, [x * 2 for x in s]])
    assert n.apply(s).shape == (STYLE_DIM,)
    fw = s[STAT_DIM:]
    assert len(fw) == len(FUNCTION_WORDS) and fw[FUNCTION_WORDS.index("the")] > 0
    assert abs(sum(function_word_freqs("the the cat")) - 2 / 3) < 1e-9


def test_style_similarities_mixed_lengths():
    a = compute_style_stats("The cat sat on the mat. It was happy.\n\n" * 30)
    b = compute_style_stats("I told you, and you said it was not his!\n\n" * 30)
    c = compute_style_stats("Of the people, by the people, for the people.\n\n" * 30)
    d = compute_style_stats("The dog sat on the rug. It was happy too.\n\n" * 30)
    old = a[:STAT_DIM]  # 기능어 빈도가 없는 이전 형식
    sims = dict(style_similarities({"a": a, "b": b, "c": c, "d": d, "old": old}, "a"))
    assert set(sims) == {"a", "b", "c", "d", "old"}
    assert abs(sims["a"] - 1) < 1e-6
    assert sims["d"] > sims["b"]
    assert style_similarities({"a": a}, "zzz") == []


def test_segments_and_merge():
    chunks = [Chunk("w", f"c{i}", i, "x" * 1000, i * 1000, (i + 1) * 1000) for i in range(30)]
    segs = make_segments(chunks, seg_chars=5000, max_segments=100)
    assert len(segs) == 6 and sum(len(s) for s in segs) == 30
    assert len(make_segments(chunks, seg_chars=1000, max_segments=3)) <= 3
    merged = merge_characters([[SegCharacter(name="Elizabeth", aliases=["Lizzy"])], [SegCharacter(name="elizabeth"), SegCharacter(name="Lizzy")]])
    assert {m["name"].lower() for m in merged} == {"elizabeth", "lizzy"}  # 별칭만으로 자동 병합하지 않음


def test_metrics_and_relevance():
    assert ndcg_at_k(["a", "b"], {"a": 2, "b": 1}) == 1.0
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}) < 1.0
    assert ndcg_at_k(["x"], {}) == 0.0
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert citation_scores(3, 4, 8) == {"accuracy": 0.75, "coverage": 0.5}
    ratings = [(f"u{i}", "base", 5) for i in range(30)]
    ratings += [(f"u{i}", "fan", 5) for i in range(30)] + [(f"x{i}", "fan", 5) for i in range(2)]
    ratings += [(f"u{i}", "other", 5) for i in range(25)] + [(f"y{i}", "other", 5) for i in range(200)]
    rel = cooccurrence_relevance(ratings, "base", min_support=20)
    assert rel["fan"] >= rel["other"]


def test_normalize_title():
    assert normalize_title("Anne of Green Gables (Anne of Green Gables, #1)") == normalize_title("Anne of Green Gables")


def _repo():
    emb = HashingEmbedder()
    repo = InMemoryRepository(emb)
    texts = {
        "1": ("Pride and Prejudice", "marriage wealth manners estate bennet darcy ball letter"),
        "2": ("Emma", "marriage matchmaking manners estate village ball"),
        "3": ("Moby Dick", "whale sea ship harpoon captain ocean voyage"),
    }
    for wid, (title, body) in texts.items():
        ch = [Chunk(wid, f"{wid}-0", 0, body, 0, len(body))]
        repo.add_work(Work(wid, title, avg_rating=4.0, rating_count=100), ch)
        vec = run(emb.embed([body]))[0]
        run(repo.save_chunk_embeddings(wid, {f"{wid}-0": vec}))
        run(repo.save_features(wid, Features([1, 2, 3, 4, 5, 6, 7, 8], vec, vec, vec)))
        run(repo.save_analysis(wid, WorkAnalysis(f"{title} summary", f"{title} content", f"{title} narrative")))
    return repo


def test_repo_similarity_and_chunk_search():
    repo = _repo()
    sims = dict(run(repo.similar_works("1", "content", 5)))
    assert sims["2"] > sims["3"]
    assert run(repo.find_work("moby dick")).work_id == "3"
    assert run(repo.search_chunks("whale harpoon", None, 1))[0].work_id == "3"
    assert run(repo.works_by_text("whale harpoon ocean", "content", 1))[0][0] == "3"


def test_graph_branches(monkeypatch):
    repo = _repo()
    decisions = {}

    async def fake_json(system, user, schema, model=None, **kw):
        if schema is RouterDecision:
            return decisions[user.split("질문:")[-1].strip()]
        if schema is nodes.Explanations:
            explain_inputs.append(user)
            ids = [line.split("work_id=")[1].split(" ")[0] for line in user.splitlines() if line.startswith("<work_id=")]
            return nodes.Explanations(items=[nodes.Reason(work_id=i, reason=f"reason-{i}") for i in ids] + [nodes.Reason(work_id="zzz", reason="x")])
        return nodes.GroundedAnswer(
            answer="a",
            claims=[nodes.Claim(claim="c", chunk_id="3-0", quote="whale sea ship harpoon"), nodes.Claim(claim="d", chunk_id="3-0", quote="not present anywhere in text")],
        )

    async def fake_text(s, u, m=None, **kw):
        texts.append(u)
        return "general"

    texts = []
    explain_inputs = []

    monkeypatch.setattr(nodes, "chat_json", fake_json)
    monkeypatch.setattr(nodes, "chat_text", fake_text)
    g = build_graph(repo)
    decisions["rec"] = RouterDecision(intent="recommend", confidence=0.9, base_title="Pride and Prejudice")
    out = run(g.ainvoke({"query": "rec"}))
    assert out["works"][0]["work_id"] == "2" and all(w["work_id"] != "1" for w in out["works"])
    # 추천 이유: 기준·추천 작품의 설명 글을 넣고, 목록에 없는 work_id의 이유는 버린다
    assert "Pride and Prejudice narrative" in explain_inputs[-1] and "Emma content" in explain_inputs[-1]
    assert out["works"][0]["reason"] == "reason-2" and "reason-2" in out["answer"] and "zzz" not in out["answer"]
    assert out["works"][0]["axis_ranks"] and "위" in out["answer"]
    decisions["txt"] = RouterDecision(intent="recommend", confidence=0.9, description="whale hunting voyage on the ocean")
    out = run(g.ainvoke({"query": "txt"}))
    assert out["works"][0]["work_id"] == "3"
    assert set(out["works"][0]["axis_scores"]) == {"content", "narrative"}
    assert all(0 <= v <= 1 for w in out["works"] for v in w["axis_scores"].values())
    decisions["none"] = RouterDecision(intent="recommend", confidence=0.9)
    assert "기준이 될 작품" in run(g.ainvoke({"query": "none"}))["answer"]
    decisions["g"] = RouterDecision(intent="grounded", confidence=0.9, base_title="Moby Dick")
    out = run(g.ainvoke({"query": "g"}))
    assert len(out["citations"]) == 1 and out["claims_total"] == 2
    decisions["low"] = RouterDecision(intent="recommend", confidence=0.1)
    assert "구체적" in run(g.ainvoke({"query": "low"}))["answer"]
    out = run(g.ainvoke({"query": "unknown"}))  # Router 실패
    assert out["error"] and "처리하지 못했습니다" in out["answer"]
    b = build_graph(repo, mode="baseline_a")
    n_explain = len(explain_inputs)
    out = run(b.ainvoke({"query": "rec"}))
    assert out["works"][0]["work_id"] == "2"
    assert len(explain_inputs) == n_explain  # 비교 실험 모드에서는 이유를 만들지 않음
    out = run(b.ainvoke({"query": "txt"}))
    assert out["works"][0]["work_id"] == "3"

    # 작품이 여러 개인 질문: 두 번째 작품을 버리지 않는다
    decisions["rec2"] = RouterDecision(intent="recommend", confidence=0.9, titles=["Pride and Prejudice", "Moby Dick"])
    out = run(g.ainvoke({"query": "rec2"}))
    assert [w["work_id"] for w in out["works"]] == ["2"]  # 기준 작품 둘 다 제외
    assert "'Pride and Prejudice', 'Moby Dick'" in out["answer"]
    assert [w["work_id"] for w in out["resolved"]] == ["1", "3"]
    decisions["g2"] = RouterDecision(intent="grounded", confidence=0.9, titles=["Moby Dick", "Emma"], search_query="whale")
    out = run(g.ainvoke({"query": "g2"}))
    assert {c.work_id for p in out["parts"] for c in p["chunks"]} == {"3", "2"}  # 작품마다 따로 회수
    assert len(out["citations"]) == 1
    decisions["gen2"] = RouterDecision(intent="general", confidence=0.9, titles=["Emma", "Moby Dick"])
    texts.clear()
    run(g.ainvoke({"query": "gen2"}))
    assert '"Emma"' in texts[0] and '"Moby Dick"' in texts[0]
    assert "Moby Dick narrative" in texts[0]  # 비교 질문에 작품 설명 글을 넣는다
    # 찾지 못한 제목은 조용히 버리지 않고 알린다
    decisions["miss"] = RouterDecision(intent="recommend", confidence=0.9, titles=["Emma", "No Such Book"])
    out = run(g.ainvoke({"query": "miss"}))
    assert "'No Such Book'" in out["answer"] and out["missing"] == ["No Such Book"] and out["works"]
    decisions["miss_all"] = RouterDecision(intent="grounded", confidence=0.9, titles=["No Such Book"])
    assert "찾지 못했습니다" in run(g.ainvoke({"query": "miss_all"}))["answer"]


def test_router_decision_titles_compat():
    d = RouterDecision.model_validate({"intent": "recommend", "confidence": 0.9, "base_title": "Emma", "titles": ["Hamlet"]})
    assert d.titles == ["Emma", "Hamlet"] and d.base_title == "Emma"
    d = RouterDecision.model_validate({"intent": "general", "confidence": 0.9, "titles": "Emma", "search_query": None})
    assert d.titles == ["Emma"] and d.search_query is None
    assert RouterDecision(intent="search", confidence=0.5).base_title is None


def test_axis_ranks():
    ranks, total = nodes.axis_ranks({"content": {"a": 0.9, "b": 0.5, "base": 1.0}, "style": {"a": 0.1, "b": 0.7}}, {"base"})
    assert total == 2 and ranks["content"] == {"a": 1, "b": 2} and ranks["style"] == {"b": 1, "a": 2}


def test_chunks_per_work():
    assert nodes.chunks_per_work(4, 1) == 4
    assert nodes.chunks_per_work(4, 2) == 2
    assert nodes.chunks_per_work(4, 3) == 2  # 작품마다 최소 2개
    assert nodes.chunks_per_work(8, 3) == 3


def test_llm_falls_back_on_quota_and_passes_params(monkeypatch):
    from novel_graph import llm

    seen = []

    async def fake_call(m, system, user, json_mode, params=None):
        seen.append((m, params))
        if m == "paid":
            raise RuntimeError("Error code: 429 - insufficient_quota: You exceeded your current quota")
        return "ok"

    monkeypatch.setattr(llm, "_call", fake_call)
    monkeypatch.setattr(llm, "_unusable", llm._Unusable())
    out = run(llm.chat_text("s", "u", "paid", fallbacks=["free"], params={"max_tokens": 10}))
    assert out == "ok" and seen == [("paid", {"max_tokens": 10}), ("free", {"max_tokens": 10})]
    assert "paid" in llm._unusable  # 크레딧 소진 모델은 한동안 다시 시도하지 않음
    seen.clear()
    run(llm.chat_text("s", "u", "paid", fallbacks=["free"]))
    assert [m for m, _ in seen] == ["free"]
    llm._unusable.ttl = 0  # 일정 시간이 지나면 다시 시도
    llm._unusable.add("paid")
    assert "paid" not in llm._unusable


def test_rate_limit_does_not_disable_model(monkeypatch):
    from novel_graph import llm

    calls = {"n": 0}

    async def fake_call(m, system, user, json_mode, params=None):
        calls["n"] += 1
        if m == "lite" and calls["n"] == 1:
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED: You exceeded your current quota, please check your plan and billing details."
            )
        return m

    monkeypatch.setattr(llm, "_call", fake_call)
    monkeypatch.setattr(llm, "_unusable", llm._Unusable())
    assert run(llm.chat_text("s", "u", "lite", fallbacks=["flash"])) == "flash"
    assert "lite" not in llm._unusable  # 한도 초과는 시간이 지나면 풀리므로 다음 요청에서 다시 사용
    assert run(llm.chat_text("s", "u", "lite", fallbacks=["flash"])) == "lite"


def test_bm25_and_rrf():
    from novel_graph.lexical import bm25_scores, hybrid_ids, rrf

    docs = {"a": "the heath at night", "b": "she fell into the weir and drowned", "c": "night night night heath"}
    s = bm25_scores("drowned in the weir at night", list(docs.values()))
    assert s[1] == max(s)  # 드문 단어(weir, drowned)가 많은 청크가 위
    assert rrf([["x", "y"], ["y", "z"]], 2) == ["y", "x"]
    assert hybrid_ids(["a", "c"], docs, "weir drowned", 2)[0] in {"a", "b"} and "b" in hybrid_ids(["a", "c"], docs, "weir drowned", 2)


def test_rubric_judge(monkeypatch):
    from novel_graph.eval import judge

    ref = {"answerable": True, "key_points": [{"point": "p1", "quote": "q1"}, {"point": "p2"}]}
    # 보류: 원문에 답이 있으면 최저점, 없으면 올바른 보류로 만점 (LLM 호출 없음)
    low = run(judge.judge_answer("q", "제공된 원문에서 근거를 확인할 수 없습니다.", [], ref))
    assert low["abstained"] and not low["correct_abstention"] and low["relevance"] == 1.0
    ok = run(judge.judge_answer("q", "제공된 원문에서 근거를 확인할 수 없습니다.", [], {"answerable": False, "key_points": []}))
    assert ok["correct_abstention"] and ok["relevance"] == 5.0

    calls = []

    async def fake_json(system, user, schema, model=None, **kw):
        calls.append(user)
        first = len(calls) == 1
        return judge.RubricJudgement(
            reasoning="r",
            key_points=["covered", "partial"] if first else ["covered"],  # 모자란 요점은 누락으로
            errors=[],
            accuracy=5 if first else 4,
            responsiveness=4,
        )

    monkeypatch.setattr(judge.llm, "chat_json", fake_json)
    r = run(judge.judge_answer("q", "answer", [{"claim": "c", "quote": "qq"}], ref, n=2))
    assert len(calls) == 2 and "p1" in calls[0] and '원문: "q1"' in calls[0] and "qq" in calls[0]
    assert r["completeness"] == pytest.approx((0.75 + 0.5) / 2) and r["accuracy"] == 4.5
    assert r["relevance"] == pytest.approx(judge.overall(4.5, 0.625, 4.0)) and r["spread"] > 0
    s = judge.summarize([r, low])
    assert s["n"] == 2 and s["abstained"] == 1 and s["wrong_abstention"] == 1


def test_agreement_spearman_and_score(tmp_path):
    from novel_graph.eval import agreement

    assert agreement.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert agreement.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    j = lambda rel, st: {"abstained": False, "relevance": rel, "point_status": [st]}
    result = {"proposed": {"details": [
        {"id": "a", "question": "qa", "answer": "x", "judge": j(4.5, ["covered", "covered"])},
        {"id": "b", "question": "qb", "answer": "y", "judge": j(2.0, ["missing", "partial"])},
        {"id": "c", "question": "qc", "answer": "z", "judge": j(3.0, ["partial", "missing"])},
    ]}}
    path = tmp_path / "h.csv"
    assert agreement.export(result, str(path), 5, "proposed", {"a": [{"point": "p"}]}) == 3
    rows = list(__import__("csv").DictReader(open(path, encoding="utf-8-sig")))
    marks = {"a": ("5", "5", "covered", "covered"), "b": ("2", "2", "missing", "missing"), "c": ("3", "4", "partial", "missing")}
    for r in rows:
        r["accuracy"], r["responsiveness"], r["point_1"], r["point_2"] = marks[r["id"]]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = __import__("csv").DictWriter(f, agreement.FIELDS)
        w.writeheader()
        w.writerows(rows)
    s = agreement.score(result, str(path), "proposed")
    assert s["n"] == 3 and s["spearman"] == pytest.approx(1.0) and s["point_agreement"] == pytest.approx(5 / 6)


def test_qa_retries_graph_errors(monkeypatch):
    from novel_graph.eval import run as ev

    monkeypatch.setattr(ev, "QA_RETRY_WAIT", 0)

    class G:
        def __init__(self, fails):
            self.n, self.fails = 0, fails

        async def ainvoke(self, state):
            self.n += 1
            return {"error": "429"} if self.n <= self.fails else {"answer": "ok"}

    g = G(2)
    res, _ = run(ev._ask_with_retry(g, "q"))
    assert res == {"answer": "ok"} and g.n == 3
    g = G(99)
    res, _ = run(ev._ask_with_retry(g, "q"))
    assert res.get("error") and g.n == ev.QA_RETRIES + 1
