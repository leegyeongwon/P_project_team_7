from typing import Optional

from langgraph.graph import END, START, StateGraph

from .nodes import make_nodes
from .repository import NovelRepository
from .state import GraphState

# route 다음 갈 수 있는 노드
ROUTE_TARGETS = ("clarify", "fail", "search", "resolve")
# resolve 다음: 작품별로 나눠 실행하는 노드(Send)와, 작품 없이 바로 가는 노드
FAN_OUT = {"work_info": "general_answer", "work_sims": "recommend_merge", "retrieve": "grounded_answer"}
RESOLVE_TARGETS = ("not_found", "general_answer", "recommend_text") + tuple(FAN_OUT)
FINAL = ("clarify", "fail", "search", "not_found", "general_answer", "recommend_merge", "recommend_text", "grounded_answer")


def build_graph(repo: NovelRepository, model: Optional[str] = None, mode: str = "proposed"):
    """질의 그래프: route → (search | clarify | fail | resolve)
    resolve는 질문에 나온 작품마다 노드를 나눠 병렬 실행(Send)하고, 결과를 모아 답변 노드에서 합친다.
      general:   work_info × 작품 수 → general_answer
      recommend: work_sims × 기준 작품 수 → recommend_merge  (설명만 있으면 recommend_text)
      grounded:  retrieve × 작품 수 → grounded_answer"""
    n = make_nodes(repo, model, mode)
    g = StateGraph(GraphState)
    g.add_node("route", n["route"])
    for name in ROUTE_TARGETS + RESOLVE_TARGETS + tuple(FAN_OUT.values()):
        if name not in g.nodes:
            g.add_node(name, n[name])
    g.add_edge(START, "route")
    g.add_conditional_edges("route", n["after_route"], {k: k for k in ROUTE_TARGETS})
    g.add_conditional_edges("resolve", n["after_resolve"], list(RESOLVE_TARGETS))
    for part, join in FAN_OUT.items():
        g.add_edge(part, join)
    for name in FINAL:
        g.add_edge(name, END)
    return g.compile()
