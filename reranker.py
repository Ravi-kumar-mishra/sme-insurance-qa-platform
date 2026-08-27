"""Cross-encoder reranker (fastembed, local, multilingual good for Japanese)."""

from __future__ import annotations

from fastembed.rerank.cross_encoder import TextCrossEncoder
from .config import config

# Initialize the local cross-encoder reranker model
_reranker = TextCrossEncoder(model_name=config.RERANK_MODEL)

def rerank(query: str, candidates: list[dict], top_n: int) -> list[dict]:
    """Rerank candidate passages using a local cross-encoder model."""
    if not candidates:
        return []
    
    # Compute cross-encoder relevance scores for each candidate text
    scores = list(_reranker.rerank(query, [c["text"] for c in candidates]))
    
    # Pair candidates with their scores, sort descending, and take the top_n
    ranked = sorted(zip(candidates, scores), key=lambda cs: cs[1], reverse=True)
    
    return [c for c, _ in ranked[:top_n]]