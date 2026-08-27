"""Qdrant hybrid store: local dense embeddings (fastembed) + sparse BM25 (fastembed, local) with RRF fusion.
One collection per product, two named vectors ("dense", "sparse"). Shared by ingest + retrieval.
"""

from __future__ import annotations
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient, models
from .config import config

# Initialize Qdrant client
qdrant = QdrantClient(url=config.QDRANT_URL)

# Initialize local embedding models (No API key or GCP needed for embeddings!)
_dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")  # Produces 384-dim dense vectors
_bm25 = SparseTextEmbedding(model_name="Qdrant/bm25")

def embed_dense(texts: list[str]) -> list[list[float]]:
    """Generate dense vectors locally using fastembed."""
    embeddings = list(_dense_model.embed(texts))
    return [e.tolist() for e in embeddings]

def _sparse(text: str) -> models.SparseVector:
    """Generate sparse BM25 vector locally."""
    emb = next(iter(_bm25.embed([text])))
    return models.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())

def ensure_collection(name: str) -> None:
    """Ensure Qdrant collection exists with both dense and sparse configurations."""
    if not qdrant.collection_exists(name):
        qdrant.create_collection(
            collection_name=name,
            vectors_config={
                "dense": models.VectorParams(
                    size=384,  # Matches BAAI/bge-small-en-v1.5 dimension size
                    distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            }
        )

def upsert(name: str, ids: list[str], texts: list[str], payloads: list[dict]) -> int:
    """Upsert text chunks into Qdrant with hybrid dense/sparse representations."""
    if not texts:
        return 0
    
    dense = embed_dense(texts)
    points = [
        models.PointStruct(
            id=ids[i],
            vector={
                "dense": dense[i],
                "sparse": _sparse(texts[i])
            },
            payload=payloads[i]
        ) for i in range(len(texts))
    ]
    
    qdrant.upsert(collection_name=name, points=points)
    return len(points)

def _filter(filters: dict | None) -> models.Filter | None:
    """Helper to convert a dictionary of filters into Qdrant filter conditions."""
    if not filters:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in filters.items()
        ]
    )

def hybrid_search(collection: str, query: str, prefetch_k: int, filters: dict | None = None) -> list[dict]:
    """Perform hybrid search combining local dense embeddings and sparse BM25 with Reciprocal Rank Fusion (RRF)."""
    if not qdrant.collection_exists(collection):
        return []
    
    qfilter = _filter(filters)
    
    # Generate local dense and sparse query representations
    dvec = embed_dense([query])[0]
    svec = _sparse(query)
    
    # Execute query using Qdrant's prefetch and RRF fusion
    res = qdrant.query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(query=dvec, using="dense", limit=prefetch_k, filter=qfilter),
            models.Prefetch(query=svec, using="sparse", limit=prefetch_k, filter=qfilter),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=prefetch_k,
        with_payload=True,
    ).points
    
    # Format and return the retrieved results
    return [
        {
            "text": h.payload.get("text", ""),
            "source": h.payload.get("source", ""),
            "article": h.payload.get("article", ""),
            "score": h.score
        }
        for h in res
    ]