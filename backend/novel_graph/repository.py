"""그래프가 사용하는 데이터 접근 인터페이스."""
from dataclasses import dataclass, field
from typing import Literal, Optional, Protocol

Axis = Literal["style", "content", "narrative"]
AXES: tuple[Axis, ...] = ("style", "content", "narrative")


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


class NovelRepository(Protocol):
    async def find_work(self, title: str) -> Optional[Work]: ...

    async def search_works(self, flt: WorkFilter, limit: int) -> list[Work]: ...

    async def get_works(self, work_ids: list[str]) -> list[Work]: ...

    async def similar_works(
        self, base_work_id: str, axis: Axis, limit: int
    ) -> list[tuple[str, float]]:
        """축별 코사인 유사도(-1~1) 상위 작품. 기준 작품 자체는 포함해도 무방."""
        ...

    async def search_chunks(
        self, query: str, work_ids: Optional[list[str]], limit: int
    ) -> list[Chunk]: ...

    async def get_analysis(self, work_id: str) -> Optional[str]: ...
