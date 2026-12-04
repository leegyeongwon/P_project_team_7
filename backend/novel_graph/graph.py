from typing import Optional

from langgraph.graph import END, START, StateGraph

from .nodes import make_nodes
from .repository import NovelRepository
from .state import GraphState

TARGETS = ("clarify", "fail", "general", "search", "recommend", "grounded")


def build_graph(repo: NovelRepository, model: Optional[str] = None, mode: str = "proposed"):
    n = make_nodes(repo, model, mode)
    g = StateGraph(GraphState)
    g.add_node("route", n["route"])
    for name in TARGETS:
        g.add_node(name, n[name])
    g.add_edge(START, "route")
    g.add_conditional_edges("route", n["after_route"], {k: k for k in TARGETS})
    for name in TARGETS:
        g.add_edge(name, END)
    return g.compile()
