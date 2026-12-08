import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, model_validator

Intent = Literal["general", "recommend", "search", "grounded"]


class RouterDecision(BaseModel):
    intent: Intent = Field(
        description="general=작품 기본 정보/일반 문답/작품 비교, recommend=문체·내용·서사 기반 유사 작품 추천, "
        "search=장르·평점 등 조건 검색, grounded=원문 근거가 필요한 질문"
    )
    confidence: float = Field(ge=0, le=1)
    titles: list[str] = Field(
        default_factory=list,
        description="질문에 나온 작품 제목 전부(언급 순서). 한국어로 물어도 영어 원제로 작성 (예: 햄릿 -> Hamlet)",
    )
    search_query: Optional[str] = Field(
        default=None,
        description="grounded일 때 답이 나오는 원문 장면을 그 소설의 문장처럼 쓴 영어 1~2문장. 질문 번역이 아니라 알고 있는 인물·장소·행동·사물을 넣은 장면 묘사 (예: Crusoe is struck with terror when he sees the print of a man's naked foot on the shore)",
    )
    description: Optional[str] = Field(
        default=None,
        description="기준 작품 없이 원하는 작품의 소재·줄거리·분위기를 설명한 추천 요청일 때, 그 설명을 영어 한 문장으로 (예: 해적과 보물찾기 바다 모험 -> Pirates, buried treasure and a sea adventure)",
    )
    weights: dict[str, float] = Field(
        default_factory=dict, description="style/content/narrative 가중치. 언급 없으면 비움"
    )
    keyword: Optional[str] = None
    min_rating: Optional[float] = None
    min_rating_count: Optional[int] = None
    order_by: Literal["rating", "popularity", "title"] = "rating"
    clarify: Optional[str] = Field(
        default=None, description="의도·기준 작품이 불명확할 때 사용자에게 되물을 문장"
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data):
        if not isinstance(data, dict):
            return data
        # null로 답한 필드는 기본값을 사용
        data = {k: v for k, v in data.items() if v is not None}
        # 이전 형식(base_title 하나)도 받는다
        base = data.pop("base_title", None)
        titles = data.get("titles") or []
        if isinstance(titles, str):
            titles = [titles]
        if base and base not in titles:
            titles = [base] + list(titles)
        data["titles"] = [t.strip() for t in titles if isinstance(t, str) and t.strip()]
        return data

    @property
    def base_title(self) -> Optional[str]:
        """첫 번째 작품 제목 (이전 코드와의 호환용)."""
        return self.titles[0] if self.titles else None


class GraphState(TypedDict, total=False):
    query: str
    history: list[dict]
    decision: RouterDecision
    confidence_threshold: float  # 라우터 프롬프트의 Langfuse config에서 읽은 값
    resolved: list[dict]  # 제목으로 찾은 작품 [{work_id, title, author, ...}]
    missing: list[str]  # 찾지 못한 제목
    # 작품별로 나눠 실행한 노드의 결과 (Send로 병렬 실행 후 합침)
    parts: Annotated[list[dict], operator.add]
    answer: str
    works: list[dict]
    citations: list[dict]
    claims_total: int
    error: str
