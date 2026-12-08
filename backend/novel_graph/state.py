from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field, model_validator

Intent = Literal["general", "recommend", "search", "grounded"]


class RouterDecision(BaseModel):
    intent: Intent = Field(
        description="general=작품 기본 정보/일반 문답, recommend=문체·내용·서사 기반 유사 작품 추천, "
        "search=장르·평점 등 조건 검색, grounded=원문 근거가 필요한 질문"
    )
    confidence: float = Field(ge=0, le=1)
    base_title: Optional[str] = Field(default=None, description="기준 작품 제목. 한국어로 물어도 영어 원제로 작성 (예: 햄릿 -> Hamlet)")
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
    def _drop_nulls(cls, data):
        # null로 답한 필드는 기본값을 사용
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data


class GraphState(TypedDict, total=False):
    query: str
    history: list[dict]
    decision: RouterDecision
    confidence_threshold: float  # 라우터 프롬프트의 Langfuse config에서 읽은 값
    answer: str
    works: list[dict]
    citations: list[dict]
    claims_total: int
    error: str
