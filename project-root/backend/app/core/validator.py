# backend/app/core/validator.py
"""
Test JSON validator for generated API tests.

Public API:
    validate_test(test_json: dict) -> (bool, str)
        - Returns (True, "") on success
        - Returns (False, "error message") on failure

Design:
- Uses jsonschema for basic structural checks.
- Adds semantic checks:
  - assertions must be objects with supported types (status_code, json_path_equals)
  - status_code must be integer and in valid HTTP range
  - payload keys/values should be JSON-serializable
  - simple email format check when a field looks like an email
- Keeps errors short and actionable for retrying LLM generation or for UI display.
"""

from __future__ import annotations

import re
import json
from typing import Any, Dict, Tuple, List, Optional
from jsonschema import validate as js_validate, ValidationError

# JSON Schema for test object
TEST_SCHEMA = {
    "type": "object",
    "properties": {
        "test_name": {"type": "string"},
        "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
        "path": {"type": "string"},
        "payload": {},
        "assertions": {
            "type": "array",
            "items": {"type": "object"}
        }
    },
    "required": ["test_name", "method", "path", "assertions"],
    "additionalProperties": False
}

EMAIL_RE = re.compile(r"^[^@]+@[^@]+\.[^@]+$")


def _is_json_serializable(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except Exception:
        return False


def _validate_assertion_structure(assertion: Dict[str, Any]) -> Optional[str]:
    """
    Validate a single assertion. Supported assertion types:
      - status_code: { "type": "status_code", "value": 200 }
      - json_path_equals: { "type": "json_path_equals", "path": "$.user.id", "value": 123 }
      - header_present: { "type": "header_present", "header": "X-Auth" }  (optional)
    Returns None if valid, otherwise an error message string.
    """
    if not isinstance(assertion, dict):
        return "Assertion must be an object"

    atype = assertion.get("type")
    if not atype:
        return "Assertion missing 'type' field"

    if atype == "status_code":
        val = assertion.get("value")
        if not isinstance(val, int):
            return "status_code assertion requires integer 'value'"
        if not (100 <= val <= 599):
            return f"status_code {val} outside HTTP range 100-599"
        return None

    if atype == "json_path_equals":
        path = assertion.get("path")
        if not path or not isinstance(path, str):
            return "json_path_equals requires string 'path'"
        if "value" not in assertion:
            return "json_path_equals requires 'value' to compare"
        # can't deeply validate the path here; assume basic sanity
        if not path.startswith("$"):
            return "json_path_equals 'path' should start with '$' (e.g. $.user.id)"
        return None

    if atype == "header_present":
        hdr = assertion.get("header")
        if not hdr or not isinstance(hdr, str):
            return "header_present requires 'header' string"
        return None

    return f"Unsupported assertion type: {atype}"


def _semantic_payload_checks(payload: Any) -> Optional[str]:
    """
    Light semantic checks for payload:
     - Must be JSON serializable
     - Heuristic: if a key contains 'email' check simple email format for string values
    """
    if payload is None:
        return None
    if not _is_json_serializable(payload):
        return "Payload is not JSON-serializable"
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(k, str) and "email" in k.lower():
                if isinstance(v, str) and v != "" and not EMAIL_RE.match(v):
                    return f"Payload field '{k}' looks like email but value '{v}' is invalid"
    return None


def _format_error(prefix: str, detail: str) -> str:
    return f"{prefix}: {detail}"


def validate_test(test_json: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Validate a generated test JSON object.
    Returns (True, "") if valid, else (False, "error message").
    """
    if not isinstance(test_json, dict):
        return False, "Test must be a JSON object"

    # Basic schema validation
    try:
        js_validate(instance=test_json, schema=TEST_SCHEMA)
    except ValidationError as e:
        # Make the message concise
        msg = str(e.message)
        # e.path can give location; include if available
        if e.path:
            path = ".".join([str(p) for p in e.path])
            return False, _format_error("schema", f"{msg} (at {path})")
        return False, _format_error("schema", msg)

    # Assertions: must be a non-empty array
    assertions = test_json.get("assertions")
    if not isinstance(assertions, list) or len(assertions) == 0:
        return False, _format_error("assertions", "must be a non-empty array")

    # Validate each assertion
    for idx, a in enumerate(assertions):
        err = _validate_assertion_structure(a)
        if err:
            return False, _format_error("assertion", f"index {idx}: {err}")

    # Payload semantic checks
    payload = test_json.get("payload", None)
    err = _semantic_payload_checks(payload)
    if err:
        return False, _format_error("payload", err)

    # path sanity: must start with '/'
    path = test_json.get("path", "")
    if not isinstance(path, str) or not path.startswith("/"):
        return False, _format_error("path", "must be a string starting with '/'")

    # method uppercase and one of allowed methods
    method = test_json.get("method", "")
    if not isinstance(method, str) or method.upper() not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
        return False, _format_error("method", f"unsupported or invalid method '{method}'")

    # test_name non-empty
    test_name = test_json.get("test_name", "")
    if not isinstance(test_name, str) or not test_name.strip():
        return False, _format_error("test_name", "must be a non-empty string")

    # All checks passed
    return True, ""


# Convenience: sanitize or normalise a test object
def sanitize_test(test_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize certain fields: uppercase method, strip path, ensure assertions list, etc.
    Does not attempt to 'fix' invalid payloads—use only after validate_test.
    """
    out = dict(test_json)
    m = out.get("method")
    if isinstance(m, str):
        out["method"] = m.upper()
    p = out.get("path")
    if isinstance(p, str):
        out["path"] = p.strip()
    a = out.get("assertions")
    if a is None:
        out["assertions"] = []
    return out


# If executed directly, run a tiny sample test
if __name__ == "__main__":
    sample = {
        "test_name": "create_user_valid",
        "method": "POST",
        "path": "/users",
        "payload": {"name": "Alice", "email": "alice@example.com"},
        "assertions": [{"type": "status_code", "value": 201}]
    }
    ok, err = validate_test(sample)
    print("OK:", ok, "ERR:", err)
