# backend/app/core/test_executor.py
"""
Simple HTTP test executor.

Public function:
    run_test(test_json: dict) -> dict

Executes an HTTP request defined by a generated test and evaluates its assertions.

Expected test_json format:
{
  "test_name": "create_user_valid",
  "method": "POST",
  "path": "/users",
  "payload": {"name": "Alice", "email": "alice@example.com"},
  "assertions": [
      {"type":"status_code","value":201},
      {"type":"json_path_equals","path":"$.name","value":"Alice"}
  ]
}

Returns result dict:
{
  "status": int,
  "body": str,
  "headers": dict,
  "elapsed": float,
  "passed": bool,
  "assertion_results": [{"type":"status_code","passed":True,"expected":201,"actual":201}, ...]
}

Configuration:
- TARGET_BASE: base URL of target API (env var, default "http://localhost:9000")
- HTTP_TIMEOUT: timeout per request in seconds (env var, default 10)
"""

from __future__ import annotations

import os
import json
import time
import logging
from typing import Any, Dict, List, Optional
import requests

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

TARGET_BASE = os.getenv("TARGET_BASE", "http://localhost:9000").rstrip("/")
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "10"))


# -------------------------
# Helpers
# -------------------------
def _json_path_extract(json_obj: Any, path: str) -> Any:
    """
    Extremely simplified JSONPath extractor.
    Supports basic paths like "$.key", "$.key1.key2", "$.key[0].name"
    Returns None if path not found.
    """
    try:
        if not path.startswith("$"):
            return None
        parts = path.lstrip("$.").replace("[", ".").replace("]", "").split(".")
        current = json_obj
        for part in parts:
            if part == "":
                continue
            if isinstance(current, list):
                idx = int(part)
                current = current[idx]
            elif isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current
    except Exception:
        return None


def _evaluate_assertions(resp: requests.Response, assertions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Evaluate assertions on the given Response.
    Returns a list of assertion results with pass/fail flags.
    """
    results = []
    try:
        json_body = None
        if resp.headers.get("Content-Type", "").startswith("application/json"):
            json_body = resp.json()
    except Exception:
        json_body = None

    for a in assertions:
        a_type = a.get("type")
        result = {"type": a_type, "passed": False, "expected": a.get("value")}
        try:
            if a_type == "status_code":
                expected = int(a.get("value"))
                result["actual"] = resp.status_code
                result["passed"] = resp.status_code == expected

            elif a_type == "json_path_equals" and json_body is not None:
                path = a.get("path")
                expected = a.get("value")
                actual = _json_path_extract(json_body, path)
                result.update({"path": path, "actual": actual})
                result["passed"] = actual == expected

            elif a_type == "header_present":
                hdr = a.get("header")
                result["actual"] = hdr in resp.headers
                result["passed"] = hdr in resp.headers

            else:
                result["note"] = "unsupported assertion type"
        except Exception as e:
            result["error"] = str(e)
        results.append(result)
    return results


# -------------------------
# Main API
# -------------------------
def run_test(test_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute the provided test definition against the target API.
    Returns structured result dict.
    """
    method = test_json.get("method", "GET").upper()
    path = test_json.get("path", "/")
    url = f"{TARGET_BASE}{path}"
    payload = test_json.get("payload", None)
    assertions = test_json.get("assertions", [])
    headers = {"Content-Type": "application/json"}
    start = time.time()

    try:
        if method in ("GET", "DELETE"):
            resp = requests.request(method, url, timeout=HTTP_TIMEOUT, headers=headers)
        else:
            resp = requests.request(method, url, json=payload, timeout=HTTP_TIMEOUT, headers=headers)

        elapsed = round(time.time() - start, 4)
        assertion_results = _evaluate_assertions(resp, assertions)
        passed = all(a.get("passed") for a in assertion_results if "passed" in a)

        result = {
            "status": resp.status_code,
            "body": resp.text[:2000],  # truncate long responses
            "headers": dict(resp.headers),
            "elapsed": elapsed,
            "passed": passed,
            "assertion_results": assertion_results,
        }
        logger.info("Test '%s' -> %s (%.3fs)", test_json.get("test_name"), "PASS" if passed else "FAIL", elapsed)
        return result

    except requests.RequestException as e:
        elapsed = round(time.time() - start, 4)
        logger.warning("Test '%s' network error: %s", test_json.get("test_name"), e)
        return {
            "status": 0,
            "body": str(e),
            "headers": {},
            "elapsed": elapsed,
            "passed": False,
            "assertion_results": [],
            "error": "request_exception",
        }
    except Exception as e:
        elapsed = round(time.time() - start, 4)
        logger.exception("Unexpected error running test '%s': %s", test_json.get("test_name"), e)
        return {
            "status": 0,
            "body": str(e),
            "headers": {},
            "elapsed": elapsed,
            "passed": False,
            "assertion_results": [],
            "error": "unexpected_exception",
        }


# -------------------------
# Self-test (manual run)
# -------------------------
if __name__ == "__main__":
    sample_test = {
        "test_name": "create_user_valid",
        "method": "POST",
        "path": "/users",
        "payload": {"name": "Alice", "email": "alice@example.com"},
        "assertions": [{"type": "status_code", "value": 201}],
    }
    print(json.dumps(run_test(sample_test), indent=2))
