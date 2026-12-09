"""키워드(BM25) 점수와 순위 결합. 원문 청크 검색에서 벡터 검색이 놓치는 고유명사·드문 단어를 보완한다."""
import collections
import math
import re

_STOP = set(
    "a an the of and or to in on at for with by from as is are was were be been being it its this that these those "
    "he she his her him they them their we our you your i me my what who whom which how why when where does do did "
    "into about after before over under not no but so if then than there here all any some one has have had".split()
)


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in _STOP]


def bm25_scores(query: str, docs: list[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """문서마다 BM25 점수. 작품 하나의 청크 안에서 계산하므로 그 작품에서 드문 단어일수록 비중이 크다."""
    toks = [tokens(d) for d in docs]
    if not toks:
        return []
    avg = sum(map(len, toks)) / len(toks) or 1.0
    df = collections.Counter(w for t in toks for w in set(t))
    n = len(toks)
    q = set(tokens(query))
    out = []
    for t in toks:
        tf = collections.Counter(t)
        s = 0.0
        for w in q:
            if tf[w]:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        out.append(s)
    return out


def rrf(rankings: list[list[str]], limit: int, k: int = 60) -> list[str]:
    """여러 순위 목록을 Reciprocal Rank Fusion으로 합친다 (점수 척도가 달라도 순위만 사용)."""
    score: dict[str, float] = collections.defaultdict(float)
    for lst in rankings:
        for i, item in enumerate(lst):
            score[item] += 1.0 / (k + i + 1)
    return sorted(score, key=lambda x: -score[x])[:limit]


def hybrid_ids(vector_ids: list[str], docs: dict[str, str], keyword_query: str, limit: int, pool: int = 40) -> list[str]:
    """벡터 검색 순위(vector_ids)와 docs 전체의 BM25 순위를 RRF로 합친 상위 limit개 id."""
    ids = list(docs)
    scores = bm25_scores(keyword_query, [docs[i] for i in ids])
    kw = [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i]) if scores[i] > 0][:pool]
    return rrf([vector_ids[:pool], kw], limit)
