from typing import Optional, Sequence

import numpy as np


def as_array(v: Sequence[float]) -> np.ndarray:
    return np.asarray(v, dtype=np.float32)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = as_array(a), as_array(b)
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if nx == 0.0 or ny == 0.0:
        return 0.0
    return float(np.dot(x, y) / (nx * ny))


def cosine_matrix(q: Sequence[float], m: np.ndarray) -> np.ndarray:
    """질의 벡터와 행렬 각 행의 코사인 유사도."""
    qv = as_array(q)
    nq = float(np.linalg.norm(qv))
    norms = np.linalg.norm(m, axis=1)
    denom = np.where(norms == 0, 1.0, norms) * (nq if nq else 1.0)
    return (m @ qv) / denom


def mean_normalized(vectors: Sequence[Sequence[float]]) -> Optional[np.ndarray]:
    """벡터 평균을 구한 뒤 L2 정규화."""
    if len(vectors) == 0:
        return None
    m = np.mean(np.stack([as_array(v) for v in vectors]), axis=0)
    n = float(np.linalg.norm(m))
    return m / n if n else m
