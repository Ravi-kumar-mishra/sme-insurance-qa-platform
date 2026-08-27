"""Central config: models, loop/retrieval params, product registry, and core GraphRAG settings."""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

class Config:
    # --- Gemini API (AI Studio) ---
    GEMINI_API_KEY: str = os.environ.get("GOOGLE_API_KEY", "")
    FLASH_MODEL: str = os.environ.get("FLASH_MODEL", "gemini-2.0-flash")
    PRO_MODEL: str = os.environ.get("PRO_MODEL", "gemini-2.5-pro")
    
    # Local fastembed model settings
    EMBED_MODEL: str = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    EMBED_DIM: int = int(os.environ.get("EMBED_DIM", "384"))

    # Answer <-> Review loop parameters
    PASSING_SCORE: int = 70
    MAX_ITERATIONS: int = 3
    TOP_K: int = 5
    PREFETCH_K: int = 20

    # Reranker model (local fastembed cross-encoder)
    RERANK_MODEL: str = os.environ.get("RERANK_MODEL", "jinaai/jina-reranker-v2-base-multilingual")

    # Qdrant (self-hosted)
    QDRANT_URL: str = os.environ.get("QDRANT_URL", "http://localhost:6333")

    # GraphRAG (Mandatory Core Feature - Neo4j)
    NEO4J_URI: str = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.environ.get("NEO4J_USER", "neo4j")
    NEO4J_PASS: str = os.environ.get("NEO4J_PASS", "testpassword")

    # Product registry (config-as-list). key = Qdrant collection = Neo4j product tag
    PRODUCTS: list[dict] = [
        {
            "key": "all_stars",
            "display_name": "ALL STARS",
            "description": "Auto insurance AIG 'ALL STARS' (typhoon, accidents, exclusions, deductible)."
        },
        {
            "key": "golden",
            "display_name": "Golden",
            "description": "AIG 'Golden' insurance product (coverage, riders, premiums)."
        },
        {
            "key": "overseas",
            "display_name": "Overseas Travel",
            "description": "Overseas travel insurance (medical, baggage, trip cancellation)."
        },
    ]

    def product_name(self, key: str) -> str:
        return next((p["display_name"] for p in self.PRODUCTS if p["key"] == key), key)

# Instantiate a singleton config object for clean importing across modules
config = Config()