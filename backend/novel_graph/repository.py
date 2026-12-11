"""그래프가 사용하는 데이터 접근 인터페이스."""
from dataclasses import dataclass, field
from typing import Literal, Optional, Protocol

Axis = Literal["style", "content", "narrative"]
AXES: tuple[Axis, ...] = ("style", "content", "narrative")
# 비교 실험용: 청크 임베딩 평균 벡터
BASELINE_AXIS = "chunk_mean"
SimAxis = Literal["style", "content", "narrative", "chunk_mean"]
# 추천 이유 설명에 쓰는 작품 설명 글: 키 -> ng_analysis 칸
PROFILE_FIELDS = {
    "narrative": "narrative_description",
    "content": "content_description",
    "mood": "mood_description",
    "style": "style_description",
}


@dataclass
class Work:
    work_id: str
    title: str
    author: Optional[str] = None
    avg_rating: Optional[float] = None
    rating_count: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class Chunk:
    work_id: str
    chunk_id: str
    seq: int
    text: str
    start: int
    end: int


@dataclass
class WorkFilter:
    keyword: Optional[str] = None
    min_rating: Optional[float] = None
    min_rating_count: Optional[int] = None
    order_by: Literal["rating", "popularity", "title"] = "rating"


@dataclass
class Features:
    style_stats: list[float]
    content_vec: list[float]
    narrative_vec: list[float]
    chunk_mean_vec: Optional[list[float]] = None


@dataclass
class WorkAnalysis:
    summary: str
    content_description: str
    narrative_description: str
    characters: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)


class NovelRepository(Protocol):
    async def find_work(self, title: str) -> Optional[Work]: ...

    async def search_works(self, flt: WorkFilter, limit: int) -> list[Work]: ...

    async def get_works(self, work_ids: list[str]) -> list[Work]: ...

    async def similar_works(
        self, base_work_id: str, axis: SimAxis, limit: int
    ) -> list[tuple[str, float]]:
        """축별 코사인 유사도(-1~1) 상위 작품. 기준 작품 자체는 포함해도 무방."""
        ...

    async def search_chunks(
        self, query: str, work_ids: Optional[list[str]], limit: int, keyword_query: Optional[str] = None
    ) -> list[Chunk]:
        """질의 임베딩과 가까운 청크. keyword_query가 있고 작품이 지정되면 그 작품 청크의 BM25 순위와 합친다(lexical.hybrid_ids)."""
        ...

    async def works_by_text(self, query: str, axis: SimAxis, limit: int) -> list[tuple[str, float]]:
        """질의 문장 임베딩과 작품 벡터(내용/서사/청크 평균)의 코사인 유사도 상위 작품."""
        ...

    async def get_analysis(self, work_id: str) -> Optional[str]: ...

    async def get_profile(self, work_id: str) -> dict[str, str]:
        """작품 설명 글 {PROFILE_FIELDS 키: 글}. 비어 있는 항목은 뺀다."""
        ...

    async def pair_ranges(self) -> dict[str, tuple[float, float]]:
        """축마다 전체 작품 쌍 유사도의 (하위 1%, 상위 1%) 값. 표시용 점수의 기준 (scoring.axis_pair_ranges)."""
        ...


class AnalysisStore(Protocol):
    """작품 분석 파이프라인이 읽고 쓰는 저장소."""

    async def list_work_ids(self) -> list[str]: ...

    async def get_work(self, work_id: str) -> Optional[Work]: ...

    async def get_chunks(self, work_id: str) -> list[Chunk]: ...

    async def has_chunk_embeddings(self, work_id: str) -> bool: ...

    async def save_chunk_embeddings(
        self, work_id: str, vectors: dict[str, list[float]]
    ) -> None: ...

    async def get_chunk_embeddings(self, work_id: str) -> dict[str, list[float]]: ...

    async def save_analysis(self, work_id: str, analysis: WorkAnalysis) -> None: ...

    async def save_features(self, work_id: str, features: Features) -> None: ...
