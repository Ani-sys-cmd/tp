from pydantic import BaseModel
from typing import Any, Dict, List

class TestCase(BaseModel):
    test_name: str
    method: str
    path: str
    payload: Dict[str, Any] = None
    assertions: List[Dict[str, Any]] = []

class TestResult(BaseModel):
    status: int
    body: str
    elapsed: float
    passed: bool
