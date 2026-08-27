"""Ingestion: policy PDFs -> markdown -> clause-aware chunks -> Qdrant (dense+sparse) + Neo4j graph.

Run from the PARENT folder:
python -m Sme_qa_bot_langgraph.ingest all_stars ./Sme_qa_bot_langgraph/policies/all_stars
"""

from __future__ import annotations

import glob
import os
import sys
import uuid
import pymupdf4llm

from .. import config, vectorstore, graph_store
from .chunking import chunk_policy

def main(product: str, folder: str) -> None:
    """Ingest policy PDFs from a folder into Qdrant hybrid search and Neo4j GraphRAG."""
    vectorstore.ensure_collection(product)
    graph_store.ensure_index()
    
    ids, texts, payloads, all_chunks = [], [], [], []

    pdf_files = glob.glob(os.path.join(folder, "*.pdf"))
    if not pdf_files:
        print(f"[!] No PDF files found in directory: {folder}")
        return

    for pdf in pdf_files:
        base_meta = {
            "source": os.path.basename(pdf),
            "product": product,
            "doc_type": "special" if "special" in pdf.lower() else "general",
            "language": "ja",
        }
        
        print(f"[*] Processing and chunking: {pdf}")
        markdown_text = pymupdf4llm.to_markdown(pdf)
        chunks = chunk_policy(markdown_text, base_meta)

        for c in chunks:
            ids.append(str(uuid.uuid4()))
            texts.append(c["text"])
            payloads.append({"text": c["text"], **c["metadata"]})
            
        all_chunks.extend(chunks)

    if not texts:
        print("[!] No chunks extracted from policies.")
        return

    # 1. Upsert into Qdrant hybrid vector store
    n = vectorstore.upsert(product, ids, texts, payloads)
    print(f"[{product}] Indexed {n} chunks (dense+sparse) into Qdrant collection '{product}'")

    # 2. Extract entities and write to Neo4j GraphRAG (Mandatory Core Feature)
    gn = graph_store.write_graph(product, all_chunks)
    print(f"[{product}] Graph: Merged ~{gn} nodes into Neo4j (product='{product}')")

if __name__ == "__main__":
    prod = sys.argv[1] if len(sys.argv) > 1 else "all_stars"
    path = sys.argv[2] if len(sys.argv) > 2 else f"./Sme_qa_bot_langgraph/policies/{prod}"
    main(prod, path)