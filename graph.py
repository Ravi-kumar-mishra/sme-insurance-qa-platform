"""The LangGraph StateGraph wiring."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from . import nodes
from .state import GraphState

def build_graph():
    g = StateGraph(GraphState)
    
    # Add nodes
    g.add_node("route", nodes.route)
    g.add_node("chitchat", nodes.chitchat)
    g.add_node("deny", nodes.deny)
    g.add_node("retrieve", nodes.retrieve_node)
    g.add_node("answer", nodes.answer)
    g.add_node("review", nodes.review)
    g.add_node("followup", nodes.followup)
    g.add_node("aggregate", nodes.aggregate)
    
    # Wire edges and conditional routing
    g.add_edge(START, "route")
    g.add_conditional_edges(
        "route", 
        nodes.route_decision, 
        {"chitchat": "chitchat", "deny": "deny", "retrieve": "retrieve"}
    )
    
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "review")
    
    g.add_conditional_edges(
        "review", 
        nodes.loop_decision, 
        {"answer": "answer", "followup": "followup"}
    )
    
    g.add_edge("followup", "aggregate")
    g.add_edge("aggregate", END)
    g.add_edge("chitchat", END)
    g.add_edge("deny", END)
    
    return g.compile()

# Module-level compiled graph (for langgraph dev and direct import)
graph = build_graph()