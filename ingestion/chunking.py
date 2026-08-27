"""Clause-aware chunker for insurance policy markdown documents.
Splits by chapters, sections, and articles to prevent separating clauses from exceptions (e.g., ただし),
prepends heading paths for context, handles long articles with sentence splitting, and merges tiny fragments.
"""

from __future__ import annotations

import re
from llama_index.core.node_parser import SentenceSplitter

_CHAPTER = re.compile(r"^\s*(?:第[0-9０-９一二三四五六七八九十]+章.*)$")
_SECTION = re.compile(r"^\s*(?:第[0-9０-９一二三四五六七八九十]+節.*)$")
_ARTICLE = re.compile(r"第?[0-9０-９]+条")

_MAX_CHARS = 1200
_MIN_CHARS = 120

_sentence = SentenceSplitter(chunk_size=512, chunk_overlap=100)

def _split_articles(text: str):
    """Split text body into individual articles."""
    matches = list(_ARTICLE.finditer(text))
    if not matches:
        yield ("", text)
        return

    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        yield (m.group(0), text[m.start():end].strip())

def chunk_policy(markdown: str, base_meta: dict) -> list[dict]:
    """Parse policy markdown into structured, clause-aware chunks with heading paths and metadata."""
    blocks = []
    para = []
    cur_ch, cur_sec = "", ""

    def flush():
        if para:
            blocks.append((cur_ch, cur_sec, "\n".join(para)))
            para.clear()

    for line in markdown.splitlines():
        ch_match = _CHAPTER.match(line)
        sec_match = _SECTION.match(line)
        
        if ch_match:
            flush()
            cur_ch = line.strip()
            cur_sec = ""
        elif sec_match:
            flush()
            cur_sec = line.strip()
        else:
            para.append(line)

    flush()

    chunks: list[dict] = []
    for ch, sec, body in blocks:
        for article, atext in _split_articles(body):
            atext = atext.strip()
            if not atext:
                continue
            
            path = " > ".join(p for p in (ch, sec, article) if p)
            header = f"[{path}]\n" if path else ""
            meta = {**base_meta, "chapter": ch, "section": sec, "article": article, "heading_path": path}
            
            pieces = [atext] if len(atext) <= _MAX_CHARS else _sentence.split_text(atext)
            for piece in pieces:
                chunks.append({"text": header + piece, "metadata": meta})

    # Merge tiny fragments to ensure sufficient context length
    merged: list[dict] = []
    for c in chunks:
        if merged and len(c["text"]) < _MIN_CHARS:
            merged[-1]["text"] += "\n" + c["text"]
        else:
        
            merged.append(c)

    return merged