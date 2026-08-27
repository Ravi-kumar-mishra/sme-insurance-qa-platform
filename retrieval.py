"""Retrieval: hybrid (dense+BM25) + mandatory core graph traversal (chunks, context, citations)."""

from __future__ import annotations
from . import config, vectorstore, graph_store

def retrieve(product: str, query: str):
    """Retrieve relevant passages using hybrid search and mandatory Neo4j graph traversal."""
    # 1. Fetch initial candidates using Qdrant hybrid search
    candidates = vectorstore.hybrid_search(product, query, config.PREFETCH_K)
    
    # 2. Always traverse the knowledge graph for structural insurance context (Core Feature)
    graph_candidates = graph_store.graph_traverse(product, query)
    candidates = candidates + graph_candidates
        
    # 3. Take the top candidates directly (LLM will handle final reasoning & noise filtering)
    top = candidates[:config.TOP_K]
    
    # 4. Extract citations for downstream generation
    citations = [
        {
            "source": h.get("source", "vector/graph"), 
            "article": h.get("article", ""), 
            "snippet": h["text"][:200]
        } 
        for h in top
    ]
    
    # 5. Build formatted context string for the LLM
    context = (
        "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(top, 1))
        if top else "(no relevant policy passages found)"
    )
    
    return top, context, citations