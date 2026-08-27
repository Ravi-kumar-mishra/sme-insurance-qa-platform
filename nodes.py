"""LangGraph nodes + control-flow decisions.

Each node takes GraphState and returns a dict of updates. This is the LangGraph equivalent 
of the ADK agents but they're graph nodes (functions), wired by edges in graph.py, not sub-agents.

Multi-product: ONE parameterized graph. route sets state['product']; downstream nodes use it to 
pick the product's Qdrant collection (retrieval) and prompt (via config.product_name).
"""

from __future__ import annotations

from . import config, llm, retrieval
from .state import GraphState

# --- Nodes ---

def route(state: GraphState) -> dict:
    catalog = "\n".join(f"- {p['key']}: {p['description']}" for p in config.PRODUCTS)
    data = llm.generate_json(
        "You are the AIG Insurance Assistant router. Decide which product the question is about.\n"
        f"Products:\n{catalog}\n"
        "If greeting/small talk, return 'chitchat'. If unclear, return 'unknown'.\n"
        'Return {"product": "<key|chitchat|unknown>", "confidence": 0.0-1.0}.',
        state["query"], 
        config.FLASH_MODEL,
    )
    return {
        "product": data.get("product", "unknown"), 
        "confidence": float(data.get("confidence", 0.0))
    }

def chitchat(state: GraphState) -> dict:
    return {
        "final_answer": "I can help with questions about your insurance products. Which product is your question about?"
    }

def deny(state: GraphState) -> dict:
    return {
        "final_answer": "You are not authorized to access this product."
    }

def retrieve_node(state: GraphState) -> dict:
    chunks, context, citations = retrieval.retrieve(state["product"], state["query"])
    return {
        "chunks": chunks, 
        "context": context, 
        "citations": citations
    }

def answer(state: GraphState) -> dict:
    name = config.product_name(state["product"])
    improvement = state.get("improvement_query", "")
    
    system = (
        f"You are an AIG underwriter for the '{name}' product. Answer STRICTLY from the CONTEXT.\n"
        "- If the answer isn't in the context, say you don't know; never invent coverage.\n"
        "- Check exclusions AND their exceptions ('however' / ただし・).\n"
        "- Be precise; reference the relevant clause."
        + (f"\nAddress this reviewer feedback: {improvement}" if improvement else "")
    )
    
    user = f"QUESTION: {state['query']}\n\nCONTEXT:\n{state.get('context', '')}"
    
    return {
        "draft_answer": llm.generate(system, user, config.FLASH_MODEL),
        "iterations": state.get("iterations", 0) + 1
    }

def review(state: GraphState) -> dict:
    name = config.product_name(state["product"])
    system = (
        f"You are a strict compliance reviewer for '{name}' answers. Grade the ANSWER against the "
        "QUESTION and CONTEXT for groundedness and completeness (did it miss an exclusion or its exception?). "
        'Return {"score": 0-100, "issues": [...], "improvement_query": "..."}.'
    )
    
    user = f"QUESTION: {state['query']}\nANSWER: {state['draft_answer']}\nCONTEXT:\n{state.get('context', '')}"
    data = llm.generate_json(system, user, config.PRO_MODEL)
    
    score = int(data.get("score", 0))
    passed = score >= config.PASSING_SCORE
    
    return {
        "review": {"score": score, "passed": passed, "issues": data.get("issues", [])},
        "improvement_query": "" if passed else data.get("improvement_query", ""),
        "critiques": data.get("issues", []),
    }

def followup(state: GraphState) -> dict:
    data = llm.generate_json(
        'Suggest 2-3 helpful follow-up questions. Return {"follow_ups": ["...", "..."]}.',
        f"QUESTION: {state['query']}\nANSWER: {state['draft_answer']}", 
        config.FLASH_MODEL,
    )
    return {"follow_ups": data.get("follow_ups", [])}

def aggregate(state: GraphState) -> dict:
    parts = [state["draft_answer"]]
    
    if state.get("citations"):
        refs = "\n".join(f"- {c.get('source', '')} {c.get('article', '')}".strip() for c in state["citations"])
        parts.append(f"\n### References\n{refs}")
        
    if state.get("follow_ups"):
        parts.append("\n### You might also ask\n" + "\n".join(f"- {q}" for q in state["follow_ups"]))
        
    return {"final_answer": "\n".join(parts)}

# --- Conditional-Edge Decisions ---

def route_decision(state: GraphState) -> str:
    p = state.get("product")
    allowed = state.get("allowed_products")
    
    if p in (None, "", "unknown", "chitchat"):
        return "chitchat"
    if allowed and p not in allowed:
        return "deny"
    return "retrieve"

def loop_decision(state: GraphState) -> str:
    r = state.get("review", {})
    if r.get("passed") or state.get("iterations", 0) >= config.MAX_ITERATIONS:
        return "followup"
    return "answer"