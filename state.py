"""Equivalent nodes read/write these keys (default reducer overwrite)."""

from __future__ import annotations
from typing import TypedDict

class GraphState(TypedDict, total=False):
    # Input
    query: str
    allowed_products: list[str]  # Optional entitlement gate

    # Routing
    product: str
    confidence: float

    # Retrieval
    chunks: list[dict]
    context: str
    citations: list[dict]

    # Answer <-> Review loop
    draft_answer: str
    review: dict
    improvement_query: str
    iterations: int
    critiques: list[str]

    # Finalize
    follow_ups: list[str]