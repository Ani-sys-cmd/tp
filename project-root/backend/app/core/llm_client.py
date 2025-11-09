# backend/app/core/llm_client.py
"""
LLM client wrapper (Gemini primary, file-cache + fallback stub).

Usage:
    from app.core.llm_client import generate, generate_json

    text = generate("Write a JSON object ...")
    obj = generate_json("Write a JSON object ...")  # returns dict or raises ValueError

Notes:
- Configure environment variables: GEMINI_API_KEY, GEMINI_API_URL (optional),
  LLM_MODEL (optional), LLM_RETRIES, LLM_BACKOFF, LLM_CACHE_DIR, MAX_LLMTOKENS.
- This module intentionally returns raw text by default; callers should validate/parse.
"""

from __future__ import annotations

import os
import json
import time
import hashlib
import logging
from typing import Optional, Any, Dict
import requests

logger = logging.getLogger(__name__)
if not logger.handlers:
    # simple default handler if app hasn't configured logging yet
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

# Configuration (via environment variables)
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_URL: str = os.getenv("GEMINI_API_URL", "").strip()  # If empty, module uses stub fallback
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-1.5")
LLM_RETRIES: int = int(os.getenv("LLM_RETRIES", "3"))
LLM_BACKOFF: float = float(os.getenv("LLM_BACKOFF", "0.8"))  # base backoff multiplier
LLM_CACHE_DIR: str = os.path.abspath(os.getenv("LLM_CACHE_DIR", os.path.join(os.path.dirname(__file__), "..", "..", ".llm_cache")))
MAX_LLMTOKENS: int = int(os.getenv("MAX_LLMTOKENS", "512"))
MAX_PROMPT_CHARS: int = int(os.getenv("MAX_PROMPT_CHARS", "12000"))

os.makedirs(LLM_CACHE_DIR, exist_ok=True)


# -------------------------
# Helpers: caching / sanitization
# -------------------------
def _cache_key(prompt: str, model: Optional[str] = None) -> str:
    key_src = (model or LLM_MODEL) + "|" + prompt
    return hashlib.sha256(key_src.encode("utf-8")).hexdigest()


def _cache_read(key: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(LLM_CACHE_DIR, f"{key}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Failed to read LLM cache (%s): %s", path, e)
        return None


def _cache_write(key: str, payload: Dict[str, Any]) -> None:
    path = os.path.join(LLM_CACHE_DIR, f"{key}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("Failed to write LLM cache (%s): %s", path, e)


def _sanitize_prompt(prompt: str) -> str:
    if not isinstance(prompt, str):
        prompt = str(prompt)
    if len(prompt) <= MAX_PROMPT_CHARS:
        return prompt
    logger.debug("Prompt truncated to %d chars", MAX_PROMPT_CHARS)
    return prompt[:MAX_PROMPT_CHARS]


# -------------------------
# Low-level request to Gemini-like endpoint
# -------------------------
def _call_gemini_api(prompt: str, *, model: Optional[str] = None, max_tokens: Optional[int] = None) -> str:
    """
    Call a Gemini-like REST endpoint. Adapt the payload parsing to the actual API response shape.
    This implementation assumes a JSON response and tries to extract the common fields.
    """
    model = model or LLM_MODEL
    max_tokens = int(max_tokens or MAX_LLMTOKENS)

    if not GEMINI_API_URL or not GEMINI_API_KEY:
        # Offline/dev fallback: deterministic JSON stub (useful for demos)
        logger.info("GEMINI_API_URL or GEMINI_API_KEY not configured — returning stubbed response.")
        stub_obj = {
            "test_name": "stub_test",
            "method": "POST",
            "path": "/users",
            "payload": {"name": "Jane Doe"},
            "assertions": [{"type": "status_code", "value": 201}],
        }
        return json.dumps(stub_obj)

    headers = {
        "Authorization": f"Bearer {GEMINI_API_KEY}",
        "Content-Type": "application/json",
    }

    body = {
        # This is a generic placeholder — replace with the real Gemini/Google body format or SDK call.
        "model": model,
        "prompt": prompt,
        "max_output_tokens": max_tokens,
        # You can add temperature/top_p/stop tokens here if desired
    }

    attempt = 0
    last_err: Optional[Exception] = None
    while attempt < LLM_RETRIES:
        attempt += 1
        try:
            logger.debug("Calling LLM (attempt %d/%d) model=%s", attempt, LLM_RETRIES, model)
            resp = requests.post(GEMINI_API_URL, headers=headers, json=body, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            # Try several common shapes to extract text
            # Shape A: { "candidates": [ {"content": "..."}, ... ] }
            if isinstance(data, dict) and "candidates" in data and isinstance(data["candidates"], list) and data["candidates"]:
                first = data["candidates"][0]
                # candidate may be dict or str
                if isinstance(first, dict):
                    text = first.get("content") or first.get("text") or json.dumps(first)
                else:
                    text = str(first)
            # Shape B: { "output": "..." } or { "text": "..." }
            elif isinstance(data, dict) and ("output" in data or "text" in data):
                text = data.get("output") or data.get("text") or json.dumps(data)
            else:
                # fallback: pretty-print the entire response
                text = json.dumps(data)
            return text
        except requests.RequestException as e:
            last_err = e
            backoff = LLM_BACKOFF * (2 ** (attempt - 1))
            logger.warning("LLM request error (attempt %d/%d): %s — sleeping %.2fs", attempt, LLM_RETRIES, e, backoff)
            time.sleep(backoff)
        except ValueError as e:
            # JSON decoding problems etc.
            last_err = e
            logger.exception("Failed to decode LLM response: %s", e)
            break

    # All retries failed: raise a helpful exception (or return stub depending on policy)
    msg = f"LLM call failed after {LLM_RETRIES} attempts"
    logger.error("%s — last error: %s", msg, last_err)
    # Write an error sentinel in cache to avoid hammering the API
    return json.dumps({"error": "llm_failed", "message": str(last_err or "unknown")})


# -------------------------
# Public API
# -------------------------
def generate(prompt: str, *, model: Optional[str] = None, max_tokens: Optional[int] = None, use_cache: bool = True) -> str:
    """
    Generate text from the configured LLM.
    - Returns the raw text response (string). Callers should parse/validate if expecting JSON.
    """
    if not isinstance(prompt, str):
        prompt = str(prompt)
    prompt = _sanitize_prompt(prompt)
    key = _cache_key(prompt, model)

    if use_cache:
        cached = _cache_read(key)
        if cached and "text" in cached:
            logger.debug("LLM cache hit")
            return cached["text"]

    text = _call_gemini_api(prompt, model=model, max_tokens=max_tokens)
    # Save to cache (always store last response)
    try:
        _cache_write(key, {"text": text, "meta": {"model": model or LLM_MODEL, "ts": time.time()}})
    except Exception as e:
        logger.warning("Failed to write LLM cache: %s", e)
    return text


def generate_json(prompt: str, *, model: Optional[str] = None, max_tokens: Optional[int] = None, use_cache: bool = True) -> Dict[str, Any]:
    """
    Convenience helper: generate text, then try to parse a JSON object out of it.
    - Raises ValueError if parsing fails.
    - Tries robust parsing by extracting the first {...} block if the top-level parse fails.
    """
    text = generate(prompt, model=model, max_tokens=max_tokens, use_cache=use_cache)
    # Quick attempt to parse JSON
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        # Sometimes model returns a list or wrapper — accept dict only
    except json.JSONDecodeError:
        # Try to extract the first balanced {...} substring
        s = text
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = s[start:end + 1]
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                # fallthrough to error
                pass
    raise ValueError("LLM output could not be parsed as a JSON object. Raw output:\n" + text)


# -------------------------
# If module executed directly, a small interactive stub
# -------------------------
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="LLM client quick test (local dev)")
    p.add_argument("--prompt", "-p", type=str, default="Generate a simple JSON test for POST /users")
    p.add_argument("--no-cache", action="store_true", help="Do not use cache")
    args = p.parse_args()
    try:
        out = generate(args.prompt, use_cache=not args.no_cache)
        print("=== RAW OUTPUT ===\n")
        print(out)
    except Exception as e:
        logger.exception("Error generating text: %s", e)
