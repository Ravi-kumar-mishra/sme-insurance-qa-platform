"""Thin Gemini wrapper (AI Studio API key). Text + JSON generation with prompt caching support."""

from __future__ import annotations
import json
from google import genai
from google.genai import types
from .config import config

# Initialize the official Google GenAI client
_client = genai.Client(api_key=config.GEMINI_API_KEY)

def generate(system: str, user: str, model: str) -> str:
    """Generate a text response from Gemini using system instructions, benefiting from implicit prompt caching."""
    resp = _client.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system
        ) if system else None,
    )
    
    # Optional: You can inspect token cache metrics in development logs
    if hasattr(resp, "usage_metadata") and resp.usage_metadata:
        cached_tokens = getattr(resp.usage_metadata, "total_cached_tokens", 0)
        if cached_tokens and cached_tokens > 0:
            print(f"[Cache Hit] {cached_tokens} tokens served from cache.")

    return resp.text or ""

def generate_json(system: str, user: str, model: str) -> dict:
    """Generate a structured JSON response from Gemini, handling markdown code blocks safely."""
    raw = generate(system + "\nRespond with ONLY JSON.", user, model)
    
    # Clean up potential markdown code block wrappers if present
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        # Direct json load attempt
        return json.loads(cleaned)
    except (ValueError, json.JSONDecodeError):
        # Fallback to finding curly brackets if extra text crept in
        try:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            return json.loads(cleaned[start:end + 1]) if start >= 0 else {}
        except (ValueError, json.JSONDecodeError):
            return {}