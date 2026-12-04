"""문체 통계 계산과 표준화."""
import re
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
STYLE_DIM = len(STYLE_FEATURES)
TTR_WINDOW = 1000  # 동일 길이 구간(단어 수)에서 어휘 다양성 비교

_WORD = re.compile(r"[A-Za-z가-힣']+")
_SENT_END = re.compile(r"(?<=[.!?])[\"”’)\]]*\s+")
_QUOTE = re.compile(r"[\"“”]")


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


def compute_style_stats(text: str) -> list[float]:
    """작품 원문에서 STYLE_FEATURES 순서의 통계 벡터를 계산."""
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
    ]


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
