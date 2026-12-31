from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import AgentDependencies, advisor_agent, retrieval_agent, router_agent
from app.agent.state import AgentState


def build_graph(deps: AgentDependencies):
    graph = StateGraph(AgentState)
    graph.add_node("router", partial(router_agent, deps=deps))
    graph.add_node("retriever", partial(retrieval_agent, deps=deps))
    graph.add_node("advisor", partial(advisor_agent, deps=deps))
    graph.add_edge(START, "router")
    graph.add_edge("router", "retriever")
    graph.add_edge("retriever", "advisor")
    graph.add_edge("advisor", END)
    return graph.compile()
