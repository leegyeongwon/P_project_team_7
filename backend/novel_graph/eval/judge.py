"""정답 요점(key_points)을 기준으로 답변 적합성을 항목별로 채점한다.

질문마다 사람이 검수한 정답 요점(2~4개, 원문 근거 포함)이 있을 때 사용한다.
- 정확성(1~5): 답변 내용이 정답 요점·원문과 모순되지 않는가
- 완전성(0~1): 정답 요점을 얼마나 담았는가 (요점마다 충족 1, 부분 0.5, 누락 0)
- 질문 대응(1~5): 물은 것에 직접 답했는가, 관계없는 내용으로 채우지 않았는가
- 적합성(1~5) = (정확성 + 완전성 점수(1+4×완전성) + 질문 대응) / 3

답변 보류("근거를 확인할 수 없습니다")는 LLM 없이 판정한다: 정답 요점이 원문에 있는 질문(answerable)이면
모든 항목 최저점, 원문으로 답할 수 없는 질문이면 올바른 보류로 보고 만점.
채점은 n번 반복해 평균한다(LLM 채점의 흔들림 완화).
"""
import asyncio
import statistics
from typing import Literal, Optional

from pydantic import BaseModel

from .. import llm

JUDGE_SYSTEM = """당신은 소설 독해 질의응답 시스템의 답변을 채점하는 평가자입니다.
질문, 정답 요점(사람이 원문으로 확인한 것), 시스템의 답변을 보고 아래 기준으로 채점하세요.
정답 요점과 원문 인용이 기준입니다. 당신이 아는 내용과 달라도 정답 요점을 따르고, 정답 요점에 없는 내용은
원문 인용이나 정답 요점과 모순될 때만 오류로 봅니다. 답변의 언어(한국어)와 표현 방식은 채점하지 않습니다.

1. key_points: 정답 요점 순서대로, 답변이 그 내용을 담았는지 판정한 값의 목록 (covered=핵심이 모두 있음, partial=일부만 또는 모호하게, missing=없음). 예: ["covered", "missing"]
2. errors: 정답 요점·원문 인용과 모순되거나 사실과 다른 답변 속 진술 (없으면 빈 목록)
3. accuracy (1~5): 5=틀린 진술 없음, 4=사소한 부정확 1개, 3=핵심이 아닌 오류 여러 개 또는 과장, 2=핵심 사실 오류, 1=대부분 틀림
4. responsiveness (1~5): 5=질문에 직접 답하고 군더더기 없음, 3=답은 있으나 초점이 흐리거나 불필요한 내용이 많음, 1=질문과 다른 것에 답함
먼저 reasoning에 판단 근거를 짧게 쓰고 점수를 매기세요."""

UNVERIFIABLE_MARK = "근거를 확인할 수 없"


Status = Literal["covered", "partial", "missing"]


class RubricJudgement(BaseModel):
    reasoning: str
    key_points: list[Status]  # 정답 요점 순서대로
    errors: list[str]
    accuracy: int
    responsiveness: int


_POINT_SCORE = {"covered": 1.0, "partial": 0.5, "missing": 0.0}


def overall(accuracy: float, completeness: float, responsiveness: float) -> float:
    """적합성(1~5): 정확성, 완전성(1+4×비율), 질문 대응의 평균."""
    return (accuracy + 1 + 4 * completeness + responsiveness) / 3


def is_abstention(answer: str, citations: list) -> bool:
    return not citations and UNVERIFIABLE_MARK in (answer or "")


def _user_prompt(question: str, answer: str, key_points: list[dict], citations: list[dict]) -> str:
    kp = "\n".join(
        f"{i}. {p['point']}" + (f'\n   원문: "{p["quote"]}"' if p.get("quote") else "") for i, p in enumerate(key_points, 1)
    )
    cites = "\n".join(f'- {c.get("claim", "")} — "{c.get("quote", "")}"' for c in citations)
    return f"질문: {question}\n\n[정답 요점]\n{kp}\n\n[시스템 답변]\n{answer}" + (f"\n\n[답변이 단 인용]\n{cites}" if cites else "")


async def judge_answer(
    question: str,
    answer: str,
    citations: list[dict],
    reference: dict,
    model: Optional[str] = None,
    n: int = 2,
) -> dict:
    """reference: {"answerable": bool, "key_points": [{"point", "quote"?}]}. 항목별 점수와 적합성을 돌려준다."""
    points = reference.get("key_points") or []
    answerable = reference.get("answerable", True) and bool(points)
    if is_abstention(answer, citations):
        s = 1.0 if answerable else 5.0
        c = 0.0 if answerable else 1.0
        return {"abstained": True, "correct_abstention": not answerable, "accuracy": s, "completeness": c,
                "responsiveness": s, "relevance": s, "errors": [], "point_status": [], "samples": 0}
    if not answerable:  # 원문으로 답할 수 없는 질문에 답을 지어냄
        return {"abstained": False, "correct_abstention": False, "accuracy": 1.0, "completeness": 0.0,
                "responsiveness": 1.0, "relevance": 1.0, "errors": ["원문 근거가 없는 질문에 답함"], "point_status": [], "samples": 0}

    user = _user_prompt(question, answer, points, citations)
    runs = await asyncio.gather(*(llm.chat_json(JUDGE_SYSTEM, user, RubricJudgement, model) for _ in range(n)))
    comp, acc, resp, status = [], [], [], []
    for r in runs:
        st = (list(r.key_points) + ["missing"] * len(points))[: len(points)]  # 개수가 모자라면 누락으로
        status.append(st)
        comp.append(sum(_POINT_SCORE[s] for s in st) / len(points))
        acc.append(max(1, min(5, r.accuracy)))
        resp.append(max(1, min(5, r.responsiveness)))
    a, c, rsp = statistics.mean(acc), statistics.mean(comp), statistics.mean(resp)
    return {
        "abstained": False,
        "correct_abstention": None,
        "accuracy": a,
        "completeness": c,
        "responsiveness": rsp,
        "relevance": overall(a, c, rsp),
        "spread": max(overall(x, y, z) for x, y, z in zip(acc, comp, resp)) - min(overall(x, y, z) for x, y, z in zip(acc, comp, resp)),
        "errors": [e for r in runs for e in r.errors],
        "point_status": status,
        "samples": n,
        "reasoning": [r.reasoning for r in runs],
    }


def summarize(rows: list[dict]) -> dict:
    """judge_answer 결과 목록의 평균과 보류 통계."""
    if not rows:
        return {}
    keys = ("relevance", "accuracy", "completeness", "responsiveness")
    out = {f"{k}_mean": statistics.mean(r[k] for r in rows) for k in keys}
    out["n"] = len(rows)
    out["abstained"] = sum(r["abstained"] for r in rows)
    out["wrong_abstention"] = sum(r["abstained"] and not r["correct_abstention"] for r in rows)
    spreads = [r["spread"] for r in rows if r.get("spread") is not None]
    out["judge_spread_mean"] = statistics.mean(spreads) if spreads else None
    return out
