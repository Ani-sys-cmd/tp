# backend/app/core/rag_store.py
"""
Lightweight RAG (Retrieval-Augmented Generation) store.

Functions:
    add_document(text: str, meta: dict = None) -> None
    bulk_add(docs: list[dict]) -> None
    retrieve(query: str, k: int = 3) -> list[dict]

Behavior:
- Maintains an in-memory and on-disk store of small text snippets (e.g., API docs, examples).
- Performs simple semantic retrieval using either:
    * TF-IDF cosine similarity (if scikit-learn available), or
    * Keyword overlap fallback (no external deps).
- Stores docs in JSON at backend/app/data/rag_store.json
"""

from __future__ import annotations

import os
import json
import math
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(handler)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

# Path to persistent JSON store
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(DATA_DIR, exist_ok=True)
STORE_PATH = os.path.join(DATA_DIR, "rag_store.json")

# Optional: use TF-IDF if available
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_TFIDF = True
except ImportError:
    HAS_TFIDF = False

# In-memory cache
_docs: List[Dict[str, Any]] = []


# -------------------------
# Core helpers
# -------------------------
def _load_store() -> None:
    """Load the rag store from disk into memory."""
    global _docs
    if not os.path.exists(STORE_PATH):
        _docs = []
        return
    try:
        with open(STORE_PATH, "r", encoding="utf-8") as f:
            _docs = json.load(f)
            if not isinstance(_docs, list):
                _docs = []
        logger.debug("Loaded %d documents into RAG store", len(_docs))
    except Exception as e:
        logger.warning("Failed to load RAG store: %s", e)
        _docs = []


def _save_store() -> None:
    """Persist the in-memory store to disk."""
    try:
        with open(STORE_PATH, "w", encoding="utf-8") as f:
            json.dump(_docs, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("Failed to save RAG store: %s", e)


def _normalize_text(t: str) -> str:
    return t.lower().strip() if isinstance(t, str) else ""


def _keyword_score(a: str, b: str) -> float:
    """Simple token overlap score between two strings."""
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / math.sqrt(len(sa) * len(sb))


# -------------------------
# Public API
# -------------------------
def add_document(text: str, meta: Optional[Dict[str, Any]] = None) -> None:
    """Add one document snippet to the store and save."""
    global _docs
    entry = {"text": text.strip(), "meta": meta or {}}
    _docs.append(entry)
    _save_store()


def bulk_add(docs: List[Dict[str, Any]]) -> None:
    """Add multiple documents in one go."""
    global _docs
    for d in docs:
        if isinstance(d, dict) and "text" in d:
            _docs.append({"text": d["text"], "meta": d.get("meta", {})})
    _save_store()


def retrieve(query: str, k: int = 3) -> List[Dict[str, Any]]:
    """
    Retrieve top-k relevant documents given a query string.
    Returns a list of dicts sorted by relevance score (descending).
    """
    global _docs
    if not _docs:
        _load_store()

    if not _docs or not query:
        return []

    query_norm = _normalize_text(query)

    # If TF-IDF is available, use cosine similarity
    if HAS_TFIDF:
        try:
            corpus = [d["text"] for d in _docs]
            vectorizer = TfidfVectorizer(stop_words="english")
            matrix = vectorizer.fit_transform(corpus + [query_norm])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
            scored = sorted(
                [{"text": _docs[i]["text"], "meta": _docs[i].get("meta", {}), "score": float(sims[i])}
                 for i in range(len(_docs))],
                key=lambda x: x["score"], reverse=True
            )
            return scored[:k]
        except Exception as e:
            logger.warning("TF-IDF retrieval failed (%s), falling back to keyword scoring", e)

    # Fallback: keyword overlap
    results = []
    for d in _docs:
        score = _keyword_score(query_norm, _normalize_text(d.get("text", "")))
        results.append({"text": d.get("text", ""), "meta": d.get("meta", {}), "score": score})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:k]


def get_all() -> List[Dict[str, Any]]:
    """Return all docs (useful for debugging)."""
    if not _docs:
        _load_store()
    return list(_docs)


def clear_store() -> None:
    """Erase all documents (use with caution)."""
    global _docs
    _docs = []
    _save_store()
    logger.info("RAG store cleared.")


# -------------------------
# Self-test (manual)
# -------------------------
if __name__ == "__main__":
    print("Testing RAG store...")
    clear_store()
    bulk_add([
        {"text": "POST /users creates a new user."},
        {"text": "GET /users/{id} retrieves user details by ID."},
        {"text": "DELETE /users/{id} removes a user from the system."}
    ])
    print("Retrieve('create user') ->", retrieve("create user", k=2))
