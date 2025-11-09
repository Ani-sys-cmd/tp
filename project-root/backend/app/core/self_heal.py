# backend/app/core/self_heal.py
"""
Self-healing pipeline.

Primary function:
    attempt_self_heal(failure_payload: dict) -> dict

Expected `failure_payload`:
{
    "test": { ... original test JSON ... },
    "result": { "status": <int>, "body": <str>, "elapsed": <float>, "passed": False }   # optional
    "context": "optional extra context string"   # optional
}

Behavior:
- Build a prompt including the failing test, failure trace, and RAG-retrieved docs (if available).
- Ask the LLM for up to SELF_HEAL_CANDIDATES JSON candidate repairs.
- Robustly parse candidate JSON (list or single object).
- Validate each candidate using validator.validate_test.
- For each valid candidate: run it via test_executor.run_test(). If it passes, accept and return.
- Return structured report including all candidates, validation errors, per-candidate run results, and accepted candidate if any.

Environment variables:
- SELF_HEAL_CANDIDATES (default 3)
- SELF_HEAL_RETRIES (retries for parsing / LLM loop; default 2)
- SELF_HEAL_RAG_K (how many docs to retrieve from rag_store; default 3)
- LLM generate function is used from app.core.llm_client

Example return:
{
  "status": "repaired",
  "accepted_index": 0,
  "accepted_candidate": {...},
  "accepted_result": {...},
  "candidates": [
      {"candidate": {...}, "valid": True, "validation_error": "", "result": {...}},
      ...
  ]
}
"""

from __future__ import annotations

import os
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from app.core.llm_client import generate, generate_json
from app.core.validator import validate_test
from app.core.test_executor import run_test
from app.core.rag_store import retrieve as rag_retrieve

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

# Config
SELF_HEAL_CANDIDATES: int = int(os.getenv("SELF_HEAL_CANDIDATES", "3"))
SELF_HEAL_RETRIES: int = int(os.getenv("SELF_HEAL_RETRIES", "2"))
SELF_HEAL_RAG_K: int = int(os.getenv("SELF_HEAL_RAG_K", "3"))


# -------------------------
# Helpers
# -------------------------
def _safe_parse_candidates(text: str) -> List[Dict[str, Any]]:
    """
    Try to parse text as JSON. Accepts either:
      - a list of candidate objects: [ {...}, {...} ]
      - a single candidate object: { ... }
    If direct parsing fails, try to extract the first JSON array '[ ... ]' or first object '{ ... }'.
    Returns a list of dicts (empty list if parsing fails).
    """
    if not text or not isinstance(text, str):
        return []

    # Try direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [p for p in parsed if isinstance(p, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    except Exception:
        pass

    # Try to find a JSON array substring
    s = text
    start_idx = s.find("[")
    end_idx = s.rfind("]")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        candidate = s[start_idx:end_idx + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return [p for p in parsed if isinstance(p, dict)]
        except Exception:
            pass

    # Fallback: find first object { ... }
    start_idx = s.find("{")
    end_idx = s.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        candidate = s[start_idx:end_idx + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            pass

    return []


def _build_heal_prompt(test: Dict[str, Any], result: Optional[Dict[str, Any]] = None, context: Optional[str] = None, rag_k: int = SELF_HEAL_RAG_K) -> str:
    """
    Build a clear, strict prompt instructing the LLM to return JSON candidate repairs.
    """
    short_test = json.dumps(test, indent=2)[:4000]
    failure_text = ""
    if result:
        failure_text = "\nFailure trace:\n" + json.dumps(result, indent=2)[:4000]

    rag_text = ""
    try:
        # if test has a path or other keywords, use as query
        query = test.get("path", "") or (context or "")
        if query:
            docs = rag_retrieve(query, k=rag_k)
            if docs:
                rag_text = "\n\nRelevant docs retrieved:\n" + "\n---\n".join([json.dumps(d, indent=2) for d in docs])
    except Exception:
        rag_text = ""

    ctx = (context or "")[:2000]
    prompt = f"""
You are an automated API test repair assistant. A previously generated test failed. Your job: propose up to {SELF_HEAL_CANDIDATES} minimal JSON test modifications (repairs) that are likely to fix the failure.

INPUT:
Original test (JSON):
{short_test}

{failure_text}

{('Additional context: ' + ctx) if ctx else ''}

{rag_text}

REQUIREMENTS:
- Output EXACTLY a JSON array of candidate test objects, e.g.:
  [
    {{ "test_name": "...", "method":"POST", "path":"/users", "payload":{{...}}, "assertions":[{{"type":"status_code","value":201}}] }},
    ...
  ]
- Each candidate must be a complete test object (same schema as original).
- Make minimal changes (tweak payload, headers, types, or assertions).
- Do NOT include any explanation or text outside the JSON array.
- If you cannot suggest a repair, return an empty JSON array: [].

Return only the JSON array.
"""
    return prompt.strip()


# -------------------------
# Public API
# -------------------------
def attempt_self_heal(failure_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Attempt to self-heal a failing test.

    Returns a report dict:
    {
        "status": "repaired" | "unrepaired" | "error",
        "accepted_index": int | None,
        "accepted_candidate": dict | None,
        "accepted_result": dict | None,
        "candidates": [
            { "candidate": {...} or raw_text, "valid": bool, "validation_error": str, "result": {...} or None }
        ],
        "error": optional error message
    }
    """
    try:
        test = failure_payload.get("test")
        if not isinstance(test, dict):
            return {"status": "error", "error": "Missing or invalid 'test' in payload", "candidates": []}
        result = failure_payload.get("result")
        context = failure_payload.get("context")

        prompt = _build_heal_prompt(test, result=result, context=context)
        logger.info("Starting self-heal for test %s", test.get("test_name", "<unnamed>"))

        # Loop attempts: call LLM, parse candidates, validate & run
        candidates_report: List[Dict[str, Any]] = []
        accepted_index: Optional[int] = None
        accepted_candidate: Optional[Dict[str, Any]] = None
        accepted_result: Optional[Dict[str, Any]] = None

        for gen_attempt in range(1, SELF_HEAL_RETRIES + 1):
            logger.debug("Self-heal: LLM generation attempt %d/%d", gen_attempt, SELF_HEAL_RETRIES)
            raw = generate(prompt)
            parsed_candidates = _safe_parse_candidates(raw)
            if not parsed_candidates:
                logger.warning("Self-heal LLM returned no parseable candidates on attempt %d", gen_attempt)
                # continue to retry until attempts exhausted
                continue

            # Limit to configured number
            parsed_candidates = parsed_candidates[:SELF_HEAL_CANDIDATES]

            # Evaluate each candidate
            for idx, cand in enumerate(parsed_candidates):
                entry = {"candidate": cand, "valid": False, "validation_error": "", "result": None}
                # Validate structurally & semantically
                try:
                    ok, verr = validate_test(cand)
                    if not ok:
                        entry["validation_error"] = verr
                        logger.debug("Candidate %d invalid: %s", idx, verr)
                        candidates_report.append(entry)
                        continue
                    entry["valid"] = True
                except Exception as e:
                    entry["validation_error"] = f"validator_exception: {e}"
                    candidates_report.append(entry)
                    continue

                # Run the candidate
                try:
                    run_res = run_test(cand)
                    entry["result"] = run_res
                    candidates_report.append(entry)
                    logger.info("Candidate %d run status=%s passed=%s", idx, run_res.get("status"), run_res.get("passed"))
                    if run_res.get("passed"):
                        accepted_index = idx
                        accepted_candidate = cand
                        accepted_result = run_res
                        # Found a repair: return immediately with full report
                        return {
                            "status": "repaired",
                            "accepted_index": accepted_index,
                            "accepted_candidate": accepted_candidate,
                            "accepted_result": accepted_result,
                            "candidates": candidates_report
                        }
                except Exception as e:
                    entry["result"] = {"error": str(e)}
                    candidates_report.append(entry)
                    logger.exception("Error running candidate %d: %s", idx, e)

            # if none passed in this generation attempt, try another generation (LLM might produce different candidates)
            logger.info("No passing candidate found in generation attempt %d", gen_attempt)

        # Exhausted attempts
        return {
            "status": "unrepaired",
            "accepted_index": None,
            "accepted_candidate": None,
            "accepted_result": None,
            "candidates": candidates_report
        }

    except Exception as e:
        logger.exception("Self-heal pipeline failed: %s", e)
        return {"status": "error", "error": str(e), "candidates": []}


# Convenience: produce candidate suggestions only (no execution)
def propose_repairs_only(failure_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ask the LLM for candidate repairs and return them without executing.
    Useful for preview or manual inspection.
    Returns {"status":"ok","candidates":[...]} or {"status":"error", ...}
    """
    try:
        test = failure_payload.get("test")
        result = failure_payload.get("result")
        context = failure_payload.get("context")
        if not isinstance(test, dict):
            return {"status": "error", "error": "Missing 'test' in payload"}

        prompt = _build_heal_prompt(test, result=result, context=context)
        raw = generate(prompt)
        parsed = _safe_parse_candidates(raw)[:SELF_HEAL_CANDIDATES]
        return {"status": "ok", "raw": raw, "candidates": parsed}
    except Exception as e:
        logger.exception("propose_repairs_only failed: %s", e)
        return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    # Quick interactive test when executed directly
    sample_test = {
        "test_name": "create_user",
        "method": "POST",
        "path": "/users",
        "payload": {"name": "fail", "email": "invalid"},
        "assertions": [{"type": "status_code", "value": 201}]
    }
    sample_result = {"status": 500, "body": "Simulated server error", "elapsed": 0.12, "passed": False}
    report = attempt_self_heal({"test": sample_test, "result": sample_result, "context": "The API requires valid email and unique users."})
    print(json.dumps(report, indent=2))
