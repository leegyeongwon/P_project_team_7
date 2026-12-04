"""문체 통계 계산과 표준화."""
import re
from collections import Counter
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Sequence

import numpy as np

STYLE_FEATURES = (
    "sent_len_mean",
    "sent_len_std",
    "sent_len_p90",
    "dialogue_ratio",
    "ttr_window",
    "avg_word_len",
    "comma_per_sentence",
    "exclaim_question_ratio",
)
# 문체 계량학(Burrows' Delta 계열)의 기능어 상대빈도. 영어 코퍼스 최빈 기능어 30개
FUNCTION_WORDS = (
    "the and to of a i in he was it that his with you had "
    "as for her not but she on at my is him be they all have"
).split()
STAT_DIM = len(STYLE_FEATURES)
STYLE_DIM = STAT_DIM + len(FUNCTION_WORDS)
TTR_WINDOW = 1000  # 동일 길이 구간(단어 수)에서 어휘 다양성 비교

_WORD = re.compile(r"[A-Za-z가-힣']+")
_SENT_END = re.compile(r"(?<=[.!?])[\"”’)\]]*\s+")
_QUOTE = re.compile(r"[\"“”]")
_EN_WORD = re.compile(r"[A-Za-z']+")


def _sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    return [s for s in _SENT_END.split(flat) if _WORD.search(s)]


def _dialogue_ratio(text: str) -> float:
    inside = total = 0
    for para in re.split(r"\n\s*\n", text):
        parts = _QUOTE.split(para)
        total += len(para)
        # 따옴표로 둘러싸인 홀수 번째 조각만 대화로 센다(짝이 안 맞는 문단은 제외)
        if len(parts) % 2 == 1:
            inside += sum(len(p) for p in parts[1::2])
    return inside / total if total else 0.0


def _ttr_windows(words: list[str]) -> float:
    if len(words) < TTR_WINDOW:
        return len(set(words)) / len(words) if words else 0.0
    vals = [
        len(set(words[i : i + TTR_WINDOW])) / TTR_WINDOW
        for i in range(0, len(words) - TTR_WINDOW + 1, TTR_WINDOW)
    ]
    return mean(vals)


def function_word_freqs(text: str) -> list[float]:
    """FUNCTION_WORDS 순서의 상대빈도(전체 단어 수 대비)."""
    words = [w.lower().strip("'") for w in _EN_WORD.findall(text)]
    if not words:
        return [0.0] * len(FUNCTION_WORDS)
    c = Counter(words)
    return [c[w] / len(words) for w in FUNCTION_WORDS]


def compute_style_stats(text: str) -> list[float]:
    """작품 원문에서 문체 벡터를 계산: STYLE_FEATURES 통계 + FUNCTION_WORDS 빈도."""
    sents = _sentences(text)
    words = [w.lower() for w in _WORD.findall(text)]
    if not sents or not words:
        return [0.0] * STYLE_DIM
    lens = [len(_WORD.findall(s)) for s in sents]
    n = len(sents)
    ends = sum(text.count(c) for c in "!?")
    return [
        mean(lens),
        pstdev(lens),
        float(np.percentile(lens, 90)),
        _dialogue_ratio(text),
        _ttr_windows(words),
        mean(len(w) for w in words),
        text.count(",") / n,
        ends / n,
    ] + function_word_freqs(text)


@dataclass
class StyleNorm:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, stats: Sequence[Sequence[float]]) -> "StyleNorm":
        m = np.asarray(stats, dtype=np.float64)
        if m.ndim != 2 or len(m) == 0:
            return cls(np.zeros(STYLE_DIM), np.ones(STYLE_DIM))
        sd = m.std(axis=0)
        return cls(m.mean(axis=0), np.where(sd < 1e-9, 1.0, sd))

    def apply(self, stats: Sequence[float]) -> np.ndarray:
        return ((np.asarray(stats, dtype=np.float64) - self.mean) / self.std).astype(np.float32)


def _zscore_cos(rows: np.ndarray, base: int) -> np.ndarray:
    norm = StyleNorm.fit(rows)
    z = (rows - norm.mean) / norm.std
    b = z[base]
    nb = np.linalg.norm(b)
    nz = np.linalg.norm(z, axis=1)
    return (z @ b) / np.where(nz * nb == 0, 1.0, nz * nb)


def style_similarities(stats: dict[str, Sequence[float]], base_id: str) -> list[tuple[str, float]]:
    """기준 작품과 각 작품의 문체 유사도(-1~1).

    통계 부분과 기능어 부분을 각각 전체 작품 기준으로 표준화해 코사인을 구한 뒤 평균한다.
    기능어 빈도가 없는(이전 형식) 작품은 통계 부분만 사용한다.
    """
    if base_id not in stats:
        return []
    ids = list(stats)
    head = np.asarray([list(stats[i])[:STAT_DIM] for i in ids], dtype=np.float64)
    bi = ids.index(base_id)
    sims = _zscore_cos(head, bi)
    full = [i for i in ids if len(stats[i]) >= STYLE_DIM]
    if base_id in full and len(full) > 2:
        fw = np.asarray([list(stats[i])[STAT_DIM:STYLE_DIM] for i in full], dtype=np.float64)
        fw_sims = dict(zip(full, _zscore_cos(fw, full.index(base_id))))
        # 두 부분의 유사도 분포 폭이 달라 한쪽이 지배하지 않도록, 기준 작품을 뺀 후보 안에서
        # 각각 평균·표준편차를 맞춘 뒤 평균하고 통계 부분의 척도로 되돌린다(-1~1 범위로 자름)
        others = [k for k, i in enumerate(ids) if i != base_id]
        m1, s1 = _mean_sd([sims[k] for k in others])
        fo = [fw_sims[i] for i in full if i != base_id]
        m2, s2 = _mean_sd(fo)
        out = []
        for i, s in zip(ids, sims):
            if i in fw_sims:
                z = ((s - m1) / s1 + (fw_sims[i] - m2) / s2) / 2
                s = float(np.clip(m1 + z * s1, -1.0, 1.0)) if i != base_id else 1.0
            out.append(s)
        sims = np.asarray(out)
    return [(i, float(s)) for i, s in zip(ids, sims)]


def _mean_sd(vals) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return 0.0, 1.0
    sd = float(a.std())
    return float(a.mean()), (sd if sd > 1e-12 else 1.0)
