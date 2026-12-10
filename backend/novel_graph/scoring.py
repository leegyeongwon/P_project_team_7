import math
from typing import Optional, Sequence

import numpy as np

from .repository import AXES, BASELINE_AXIS, Axis
from .style import style_similarities

# 표시용 점수의 기준: 전체 작품 쌍 유사도 분포의 이 분위수를 0과 1로 둔다
PAIR_LOW_Q, PAIR_HIGH_Q = 1.0, 99.0


def to_unit(cosine: float) -> float:
    """코사인 유사도(-1~1)를 0~1로 변환."""
    return (max(-1.0, min(1.0, cosine)) + 1.0) / 2.0


def normalize_weights(weights: dict[str, float], available: set[str]) -> dict[str, float]:
    """음수 제거, 사용할 수 없는 축 제외 후 합이 1이 되도록 재정규화.
    가중치가 모두 0이거나 비어 있으면 사용 가능한 축에 균등 배분."""
    use = [a for a in AXES if a in available]
    if not use:
        return {}
    w = {a: max(0.0, float(weights.get(a, 0.0))) for a in use}
    total = sum(w.values())
    if total <= 0:
        return {a: 1.0 / len(use) for a in use}
    return {a: v / total for a, v in w.items()}


def _standardizer(values: list[float]):
    """후보 집합 안에서의 z-점수 함수. 값이 하나뿐이거나 모두 같으면 0."""
    if len(values) < 2:
        return lambda v: 0.0
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
    if sd < 1e-12:
        return lambda v: 0.0
    return lambda v: (v - m) / sd


def combine_scores(
    per_axis: dict[Axis, dict[str, float]],
    weights: dict[str, float],
    exclude: set[str],
    limit: int,
    ranges: Optional[dict[str, tuple[float, float]]] = None,
) -> list[dict]:
    """축별 코사인 유사도를 가중 결합해 상위 작품 목록을 반환.

    축마다 유사도 분포가 다르므로(문체 통계는 -1~1로 넓고, 임베딩은 좁은 범위에 몰림)
    후보 작품들 안에서 축별로 표준화(z-점수)한 뒤 가중합한다. 종합 점수는 가중합 z를
    표준정규 누적분포로 0~1에 대응시킨 값이다(순위 보존). axis_scores는 (s+1)/2 변환값.
    작품이 어떤 축에 없으면 그 축을 제외하고 해당 작품의 가중치를 재정규화.

    ranges(축 -> 전체 작품 쌍 유사도 기준 범위)를 주면 점수를 apply_display_scores 값으로 바꾸고
    그 점수로 순위를 매긴다. 사용하는 축 중 하나라도 범위가 없으면 위 방식 그대로 둔다."""
    available = {a for a, m in per_axis.items() if m}
    base_w = normalize_weights(weights, available)
    work_ids = {wid for a in base_w for wid in per_axis[a]} - exclude
    zfn = {a: _standardizer([v for wid, v in per_axis[a].items() if wid in work_ids]) for a in base_w}
    ranked = []
    for wid in work_ids:
        present = {a for a in base_w if wid in per_axis[a]}
        w = normalize_weights(base_w, present)
        axis_scores = {a: to_unit(per_axis[a][wid]) for a in w}
        z = sum(w[a] * zfn[a](per_axis[a][wid]) for a in w)
        ranked.append({"work_id": wid, "score": 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))), "axis_scores": axis_scores})
    if ranges and base_w and all(a in ranges for a in base_w):
        apply_display_scores(ranked, per_axis, weights, ranges)
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked[:limit]


def blend_z(score_maps: dict[str, dict[str, float]], weights: dict[str, float]) -> dict[str, float]:
    """여러 유사도 목록을 각각 표준화(z)해 가중합한다. 일부 목록에만 있는 작품은 있는 목록만으로 재정규화."""
    zfn = {k: _standardizer(list(m.values())) for k, m in score_maps.items() if m and weights.get(k, 0) > 0}
    out: dict[str, float] = {}
    for wid in {w for k in zfn for w in score_maps[k]}:
        present = [k for k in zfn if wid in score_maps[k]]
        tot = sum(weights[k] for k in present)
        out[wid] = sum(weights[k] * zfn[k](score_maps[k][wid]) for k in present) / tot
    return out


def pair_range(values: Sequence[float]) -> Optional[tuple[float, float]]:
    """작품 쌍 유사도 목록의 (하위 1%, 상위 1%) 값. 값이 너무 적거나 폭이 없으면 None."""
    if len(values) < 3:
        return None
    lo, hi = (float(x) for x in np.percentile(np.asarray(values, dtype=np.float64), [PAIR_LOW_Q, PAIR_HIGH_Q]))
    return (lo, hi) if hi - lo > 1e-9 else None


def axis_pair_ranges(
    vectors: dict[str, dict[str, Sequence[float]]], style_stats: dict[str, Sequence[float]]
) -> dict[str, tuple[float, float]]:
    """축마다 모든 작품 쌍(자기 자신 제외)의 유사도 분포에서 표시 기준 범위를 구한다.

    vectors: 축 -> {작품ID: 벡터} (content, narrative, chunk_mean), style_stats: 작품ID -> 문체 수치
    """
    out: dict[str, tuple[float, float]] = {}
    for axis, vecs in vectors.items():
        if len(vecs) < 3:
            continue
        m = np.asarray(list(vecs.values()), dtype=np.float64)
        norms = np.linalg.norm(m, axis=1)
        m = m / np.where(norms == 0, 1.0, norms)[:, None]
        sims = m @ m.T
        r = pair_range(sims[np.triu_indices(len(m), k=1)])
        if r:
            out[axis] = r
    if len(style_stats) >= 3:
        vals = [v for wid in style_stats for other, v in style_similarities(style_stats, wid) if other != wid]
        r = pair_range(vals)
        if r:
            out["style"] = r
    return out


def calibrated(value: float, rng: tuple[float, float]) -> float:
    """유사도를 전체 작품 쌍 기준 0~1로: 하위 1% 쌍 수준이면 0, 상위 1% 쌍 수준 이상이면 1."""
    lo, hi = rng
    return min(1.0, max(0.0, (value - lo) / (hi - lo)))


def apply_display_scores(
    ranked: list[dict],
    per_axis: dict[str, dict[str, float]],
    weights: dict[str, float],
    ranges: dict[str, tuple[float, float]],
) -> list[dict]:
    """combine_scores 결과의 표시용 점수를 전체 작품 쌍 기준 값으로 바꾼다 (순위는 그대로).

    combine_scores의 score는 후보 안에서의 상대 위치라 상위 작품은 늘 1 가까이에 몰리고,
    (s+1)/2 축 점수는 임베딩 코사인이 0.4~0.9에 몰려 있어 모든 작품이 0.7~0.9로 보인다.
    여기서는 축 점수를 calibrated 값으로, score를 그 가중 평균으로 둔다.
    기준 범위가 없는 축은 기존 값을 그대로 둔다."""
    available = {a for a, m in per_axis.items() if m}
    base_w = normalize_weights(weights, available)
    for r in ranked:
        present = {a for a in base_w if r["work_id"] in per_axis[a] and a in ranges}
        if not present:
            continue
        w = normalize_weights(base_w, present)
        cal = {a: calibrated(per_axis[a][r["work_id"]], ranges[a]) for a in w}
        r["axis_scores"] = {**r["axis_scores"], **cal}
        r["score"] = sum(w[a] * cal[a] for a in w)
    return ranked


def baseline_ranges(ranges: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Baseline A는 content 자리에 청크 평균 벡터 유사도를 쓰므로 그 범위를 content로 옮긴다."""
    return {"content": ranges[BASELINE_AXIS]} if BASELINE_AXIS in ranges else {}
