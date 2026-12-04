"""유저 평점으로부터 유사 작품 탐색의 적합도(0/1/2)를 생성한다."""
import csv
from collections import defaultdict
from typing import Iterable, Optional

LIKE_THRESHOLD = 4


def load_ratings_csv(path: str, key: str = "pg_id") -> list[tuple[str, str, int]]:
    with open(path, encoding="utf8", newline="") as f:
        return [(r["user_id"], r[key], int(r["rating"])) for r in csv.DictReader(f)]


def title_map(path: str, key: str = "pg_id") -> dict[str, str]:
    with open(path, encoding="utf8", newline="") as f:
        return {r[key]: r["title"] for r in csv.DictReader(f)}


def cooccurrence_relevance(
    ratings: Iterable[tuple[str, str, int]],
    base: str,
    candidates: Optional[set[str]] = None,
    min_support: int = 20,
    high_q: float = 0.8,
    mid_q: float = 0.5,
) -> dict[str, int]:
    """기준 작품을 좋아한(>=4점) 유저가 후보도 좋아하는 비율의 lift로 적합도를 매긴다.

    lift = P(후보를 좋아함 | 기준을 좋아함) / P(후보를 좋아함)
    공동 평가자가 min_support 미만인 후보는 판단 불가로 제외하고,
    나머지를 lift 분위수로 2(상위), 1(중간), 0(그 외)으로 나눈다.
    """
    likes: dict[str, set[str]] = defaultdict(set)
    users: set[str] = set()
    for u, w, r in ratings:
        users.add(u)
        if r >= LIKE_THRESHOLD:
            likes[w].add(u)
    fans = likes.get(base, set())
    if not fans or not users:
        return {}
    lifts: dict[str, float] = {}
    for w, lw in likes.items():
        if w == base or (candidates is not None and w not in candidates):
            continue
        co = len(fans & lw)
        if co < min_support or not lw:
            continue
        lifts[w] = (co / len(fans)) / (len(lw) / len(users))
    if not lifts:
        return {}
    ordered = sorted(lifts.values())

    def q(p: float) -> float:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    hi, mid = q(high_q), q(mid_q)
    return {w: (2 if v >= hi else 1 if v >= mid else 0) for w, v in lifts.items()}
