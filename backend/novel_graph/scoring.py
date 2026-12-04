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


def combine_scores(
    per_axis: dict[Axis, dict[str, float]],
    weights: dict[str, float],
    exclude: set[str],
    limit: int,
) -> list[dict]:
    """축별 코사인 유사도를 가중 결합해 상위 작품 목록을 반환.
    작품이 어떤 축에 없으면 그 축을 제외하고 해당 작품의 가중치를 재정규화."""
    available = {a for a, m in per_axis.items() if m}
    base_w = normalize_weights(weights, available)
    work_ids = {wid for a in base_w for wid in per_axis[a]} - exclude
    ranked = []
    for wid in work_ids:
        present = {a for a in base_w if wid in per_axis[a]}
        w = normalize_weights(base_w, present)
        axis_scores = {a: to_unit(per_axis[a][wid]) for a in w}
        score = sum(w[a] * axis_scores[a] for a in w)
        ranked.append({"work_id": wid, "score": score, "axis_scores": axis_scores})
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked[:limit]
