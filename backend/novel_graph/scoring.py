import math

from .repository import AXES, Axis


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
) -> list[dict]:
    """축별 코사인 유사도를 가중 결합해 상위 작품 목록을 반환.

    축마다 유사도 분포가 다르므로(문체 통계는 -1~1로 넓고, 임베딩은 좁은 범위에 몰림)
    후보 작품들 안에서 축별로 표준화(z-점수)한 뒤 가중합한다. 종합 점수는 가중합 z를
    표준정규 누적분포로 0~1에 대응시킨 값이다(순위 보존). axis_scores는 (s+1)/2 변환값.
    작품이 어떤 축에 없으면 그 축을 제외하고 해당 작품의 가중치를 재정규화."""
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
