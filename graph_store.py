"""GraphRAG (Neo4j, local). LLM extraction at ingest; entry lookup + traverse at query.

Nodes tagged by product (isolation) and MERGEd (entity resolution).
"""

from __future__ import annotations

import json
from google import genai
from google.genai import types
from neo4j import GraphDatabase

from .config import config

_driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASS))
_genai = genai.Client(api_key=config.GEMINI_API_KEY)

NODE_TYPES = ["Coverage", "Exclusion", "Exception", "Rider", "Definition", "Amount", "Clause"]
REL_TYPES = ["COVERS", "EXCLUDES", "HAS_EXCEPTION", "MODIFIES", "DEFINES", "REQUIRES"]

_EXTRACT_PROMPT = (
    "Extract insurance entities and relationships from the TEXT as JSON.\n"
    f"Allowed node types: {NODE_TYPES}\n"
    f"Allowed relationship types: {REL_TYPES}\n"
    'Return ONLY JSON: {"nodes": [{"name": ..., "type": ..., "text": ...}], "edges": [{"from": ..., "to": ..., "type": ...}]}\n'
    "TEXT:\n{chunk}"
)

def _extract(chunk_text: str) -> dict:
    """Extract graph entities and edges from a text chunk using Gemini."""
    try:
        resp = _genai.models.generate_content(
            model=config.FLASH_MODEL, 
            contents=_EXTRACT_PROMPT.replace("{chunk}", chunk_text)
        )
        raw = resp.text or ""
        
        # Clean markdown code blocks if present
        cleaned = raw.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except (ValueError, json.JSONDecodeError):
            s, e = cleaned.find("{"), cleaned.rfind("}")
            return json.loads(cleaned[s:e + 1]) if s >= 0 else {"nodes": [], "edges": []}
            
    except (ValueError, json.JSONDecodeError, Exception):
        return {"nodes": [], "edges": []}

def ensure_index() -> None:
    """Create fulltext index on Concept nodes for hybrid text search across graph elements."""
    with _driver.session() as s:
        s.run("CREATE FULLTEXT INDEX conceptText IF NOT EXISTS FOR (n:Concept) ON EACH [n.name, n.text]")

def write_graph(product: str, chunks: list[dict]) -> int:
    """Extract entities and write them into Neo4j with product isolation."""
    n = 0
    with _driver.session() as s:
        for c in chunks:
            data = _extract(c["text"])
            
            for node in data.get("nodes", []):
                s.run(
                    "MERGE (x:Concept {name: $name, product: $p}) "
                    "SET x.type = $type, x.text = $text",
                    name=node.get("name", ""), 
                    p=product, 
                    type=node.get("type", ""), 
                    text=node.get("text", "")
                )
                n += 1
                
            for e in data.get("edges", []):
                s.run(
                    "MATCH (a:Concept {name: $f, product: $p}), (b:Concept {name: $t, product: $p}) "
                    "MERGE (a)-[:REL {type: $ty}]->(b)",
                    f=e.get("from", ""), 
                    t=e.get("to", ""), 
                    p=product, 
                    ty=e.get("type", "")
                )
    return n

def graph_traverse(product: str, query: str, limit: int = 10) -> list[dict]:
    """Traverse the knowledge graph using a fulltext entry point matched to the query."""
    with _driver.session() as s:
        rows = s.run(
            "CALL db.index.fulltext.queryNodes('conceptText', $q) YIELD node "
            "WHERE node.product = $p "
            "WITH node LIMIT 3 "
            "MATCH (node)-[r*1..2]-(rel:Concept {product: $p}) "
            "RETURN DISTINCT rel.name AS name, rel.text AS text LIMIT $limit",
            q=query, p=product, limit=limit
        )
        return [
            {"text": f"{r['name']}: {r['text']}", "source": "graph", "article": ""} 
            for r in rows if r["text"]
        ]