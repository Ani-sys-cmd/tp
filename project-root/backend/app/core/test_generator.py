# backend/app/core/test_generator.py
"""
RAG-aware structured API test generator.

Public functions:
- generate_test(openapi_spec: Optional[dict], endpoint: Optional[str]) -> dict
    Attempts to produce a validated test case (dict). Always returns a dict:
      - a valid generated test (preferred), or
      - a validated heuristic fallback.

Design goals:
- Ask the LLM to output exactly one JSON object (no explanation).
- Use local RAG retrievals (if available) to provide context.
- Robust JSON parsing and validation; retry a few times.
"""

from __future__ import annotations

import json
import logging
from typing import Optional, Dict, Any, List

from app.core.llm_client import generate, generate_json
from app.core.validator import validate_test
from app.core.rag_store import retrieve as rag_retrieve

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Tweakable parameters (env override possible if desired)
MAX_GEN_ATTEMPTS = 3
RAG_K = 3


def _safe_parse_json_like(text: str) -> Optional[Any]:
    """
    Try to parse text as JSON. If top-level parse fails, attempt to find the first
    balanced {...} object and parse that. Returns parsed object or None.
    """
    if not text or not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text)
        return parsed
    except json.JSONDecodeError:
        # find first balanced { ... } block (naive)
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        candidate = text[start:end + 1]
        try:
            parsed = json.loads(candidate)
            return parsed
        except Exception:
            return None


def _build_prompt(openapi_spec: Optional[Dict[str, Any]], endpoint: Optional[str], examples: Optional[List[str]] = None) -> str:
    """
    Creates a strict instruction to the LLM requesting a single JSON object
    that matches the expected test schema.
    """
    # Minimal OpenAPI snippet (avoid sending huge specs)
    spec_snippet = ""
    if openapi_spec:
        try:
            # include only endpoints and brief param info if available
            eps = openapi_spec.get("endpoints") or openapi_spec.get("paths") or {}
            spec_snippet = json.dumps(eps, indent=2)[:4000]
        except Exception:
            spec_snippet = ""

    rag_text = ""
    if openapi_spec and "description" in openapi_spec:
        try:
            docs = rag_retrieve(openapi_spec.get("description", "")[:512], k=RAG_K)
            if docs:
                rag_text = "\n\nRelevant retrieved docs:\n" + "\n---\n".join([json.dumps(d, indent=2) for d in docs])
        except Exception:
            rag_text = ""

    examples_text = ""
    if examples:
        examples_text = "\n\nExamples:\n" + "\n\n".join(examples)

    # Compose prompt: instruct to return a single JSON object and nothing else
    prompt = f"""
You are an API test generator. Output EXACTLY ONE JSON object (no surrounding text, no markdown,
no explanation). The JSON must follow this schema with these keys:
- test_name: string
- method: one of ["GET","POST","PUT","PATCH","DELETE"]
- path: string (the API path)
- payload: object or null
- assertions: array of assertion objects (e.g. {{ "type":"status_code", "value":201 }})

Context (only use what's relevant):
{spec_snippet}

{rag_text}

{examples_text}

TASK: Generate a single test for endpoint: {endpoint if endpoint else 'unknown'}.
Keep payload minimal and realistic. Provide at least one assertion checking status code.
"""
    return prompt.strip()


def heuristic_test(openapi_spec: Optional[Dict[str, Any]], endpoint: Optional[str]) -> Dict[str, Any]:
    """
    Simple deterministic fallback test generator.
    """
    path = endpoint or "/"
    method = "GET"
    # try to infer method from spec if possible
    if openapi_spec:
        try:
            endpoints = openapi_spec.get("endpoints") or openapi_spec.get("paths")
            if endpoints and isinstance(endpoints, list):
                maybe = next((e for e in endpoints if e.get("path") == endpoint), None)
                if maybe:
                    method = maybe.get("method", method).upper()
        except Exception:
            pass
    payload = None if method in ("GET", "DELETE") else {"sample": "value"}
    assertions = [{"type": "status_code", "value": 200}]
    test_name = f"heuristic_{method}_{path.replace('/', '_')}".strip("_")
    return {"test_name": test_name, "method": method, "path": path, "payload": payload, "assertions": assertions}


def _validate_and_return(candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Validate using validator.validate_test. Return candidate if OK otherwise None.
    """
    ok, err = validate_test(candidate)
    if ok:
        return candidate
    logger.debug("Candidate failed validation: %s", err)
    return None


def generate_test(openapi_spec: Optional[Dict[str, Any]] = None, endpoint: Optional[str] = None) -> Dict[str, Any]:
    """
    Main entrypoint. Attempts to generate a validated test via the LLM (with RAG context).
    Retries a few times and falls back to the heuristic generator.
    Always returns a dict that should be safe to pass to the test executor.
    """
    prompt = _build_prompt(openapi_spec, endpoint, examples=[
        json.dumps({
            "test_name": "create_user_valid",
            "method": "POST",
            "path": "/users",
            "payload": {"name": "Alice", "email": "alice@example.com"},
            "assertions": [{"type": "status_code", "value": 201}]
        }, indent=2),
        json.dumps({
            "test_name": "get_user_not_found",
            "method": "GET",
            "path": "/users/9999",
            "payload": None,
            "assertions": [{"type": "status_code", "value": 404}]
        }, indent=2)
    ])

    last_err = None
    for attempt in range(1, MAX_GEN_ATTEMPTS + 1):
        try:
            logger.info("Generating test (attempt %d/%d) for endpoint=%s", attempt, MAX_GEN_ATTEMPTS, endpoint)
            text = generate(prompt)
            parsed = _safe_parse_json_like(text)
            if parsed is None:
                logger.warning("LLM output could not be parsed as JSON on attempt %d.", attempt)
                last_err = "json_parse_failed"
                continue

            # If the model returns a list, try to pick the first dict
            if isinstance(parsed, list) and parsed:
                parsed_obj = parsed[0]
            else:
                parsed_obj = parsed

            if not isinstance(parsed_obj, dict):
                logger.warning("Parsed LLM output is not a JSON object (attempt %d).", attempt)
                last_err = "not_a_dict"
                continue

            valid = _validate_and_return(parsed_obj)
            if valid:
                logger.info("Generated test validated successfully.")
                return valid
            else:
                last_err = "validation_failed"
                # continue retrying to allow LLM to correct
        except Exception as e:
            logger.exception("Error during test generation attempt %d: %s", attempt, e)
            last_err = str(e)

    # If we get here, generation failed; fallback to heuristic
    logger.info("Falling back to heuristic test generator (last_err=%s)", last_err)
    fallback = heuristic_test(openapi_spec, endpoint)
    # ensure heuristic passes validation (it should)
    ok, err = validate_test(fallback)
    if not ok:
        # if weirdly invalid, make minimal conforming test
        logger.warning("Heuristic test failed validation (err=%s). Returning minimal conforming test.", err)
        return {"test_name": "minimal_fallback", "method": "GET", "path": endpoint or "/", "payload": None, "assertions": [{"type": "status_code", "value": 200}]}
    return fallback


# convenience alias used by endpoint stub earlier
def generate_test_stub(openapi_spec: Optional[Dict[str, Any]], endpoint: Optional[str]):
    return generate_test(openapi_spec, endpoint)


# small interactive CLI for quick checks
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", "-e", type=str, default="/users")
    args = p.parse_args()
    test = generate_test(None, args.endpoint)
    print(json.dumps(test, indent=2))
