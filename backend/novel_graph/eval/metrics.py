import math
from typing import Optional, Sequence


def dcg(rels: Sequence[float]) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(ranked_ids: Sequence[str], relevance: dict[str, int], k: int = 5) -> float:
    """relevance: 작품ID -> 0(무관)/1(부분 적합)/2(적합). 목록에 없는 작품은 0."""
    gains = [relevance.get(i, 0) for i in ranked_ids[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    denom = dcg(ideal)
    return dcg(gains) / denom if denom > 0 else 0.0


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * p / 100.0
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def citation_scores(supported: int, cited: int, claims_total: int) -> dict[str, Optional[float]]:
    """accuracy: 인용-주장 쌍 중 실제로 지지하는 비율, coverage: 근거가 필요한 주장 중 유효 인용이 연결된 비율."""
    return {
        "accuracy": supported / cited if cited else None,
        "coverage": cited / claims_total if claims_total else None,
    }
