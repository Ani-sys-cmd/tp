# backend/app/api/endpoints.py
"""
FastAPI endpoints that wire together generation, execution, self-heal, DB persistence and RL.
"""

from __future__ import annotations

import threading
import uuid
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel

from app.core import test_generator, test_executor, self_heal, rl_agent
from app.db import init_db, add_test, add_run, add_repair, get_tests, get_runs, get_repairs

logger = logging.getLogger(__name__)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(ch)
logger.setLevel("INFO")

router = APIRouter()

# Ensure DB tables exist at import time (safe for local dev)
init_db()

# In-memory job store for background RL jobs (simple)
RL_JOBS: Dict[str, Dict[str, Any]] = {}


# -------------------------
# Request/response models
# -------------------------
class GenerateRequest(BaseModel):
    openapi_spec: Optional[Dict[str, Any]] = None
    endpoint: Optional[str] = None


class GenerateResponse(BaseModel):
    test_id: int
    test: Dict[str, Any]


class RunRequest(BaseModel):
    # Either provide a full test JSON in 'test' or specify test_id
    test: Optional[Dict[str, Any]] = None
    test_id: Optional[int] = None


class RunResponse(BaseModel):
    run_id: Optional[int]
    result: Dict[str, Any]


class HealRequest(BaseModel):
    # Accept either test_id or inline test/result/context
    test_id: Optional[int] = None
    test: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    context: Optional[str] = None


class HealResponse(BaseModel):
    status: str
    accepted_index: Optional[int] = None
    accepted_candidate: Optional[Dict[str, Any]] = None
    accepted_result: Optional[Dict[str, Any]] = None
    candidates: Optional[list] = None
    report_saved: bool = False


class RLJobStatus(BaseModel):
    job_id: str
    status: str
    result: Optional[Dict[str, Any]] = None


# -------------------------
# Endpoints
# -------------------------
@router.post("/generate_test", response_model=GenerateResponse)
def generate_test(req: GenerateRequest):
    """
    Generate a structured test via LLM + RAG, validate it, save to DB and return test_id.
    """
    test = test_generator.generate_test(req.openapi_spec, req.endpoint)
    # save to DB
    name = test.get("test_name") or f"generated_{uuid.uuid4().hex[:8]}"
    db_obj = add_test(name, test)
    return {"test_id": db_obj.id, "test": test}


@router.post("/run_test", response_model=RunResponse)
def run_test(req: RunRequest):
    """
    Run a test:
    - If test_id provided: load the test from DB and run it.
    - If test provided inline: run it (optionally persistent: we store the test first).
    The function persists the run result and returns run id + result.
    """
    if req.test_id is None and req.test is None:
        raise HTTPException(status_code=400, detail="Either 'test_id' or 'test' must be provided")

    # load or save test
    test_obj = None
    if req.test_id is not None:
        tests = get_tests(limit=1000)
        found = next((t for t in tests if t["id"] == req.test_id), None)
        if not found:
            raise HTTPException(status_code=404, detail=f"Test id {req.test_id} not found")
        test_obj = found["json"]
        test_db_id = found["id"]
    else:
        test_obj = req.test
        # persist generated inline test for traceability
        name = test_obj.get("test_name") or f"inline_{uuid.uuid4().hex[:8]}"
        db_item = add_test(name, test_obj)
        test_db_id = db_item.id

    # Execute
    result = test_executor.run_test(test_obj)
    # persist run
    run_db = add_run(test_db_id, result)
    return {"run_id": run_db.id, "result": result}


@router.post("/heal", response_model=HealResponse)
def heal_endpoint(req: HealRequest):
    """
    Attempt self-heal for a failing test. Accepts test_id or inline test+result.
    Saves repair report to DB if the test exists / was persisted.
    """
    payload = {"test": None, "result": None, "context": None}
    test_db_id = None

    if req.test_id is not None:
        # locate stored test
        tests = get_tests(limit=1000)
        found = next((t for t in tests if t["id"] == req.test_id), None)
        if not found:
            raise HTTPException(status_code=404, detail=f"Test id {req.test_id} not found")
        payload["test"] = found["json"]
        test_db_id = found["id"]
    elif req.test is not None:
        payload["test"] = req.test
        # optionally persist this inline test for traceability
        name = payload["test"].get("test_name") or f"inline_{uuid.uuid4().hex[:8]}"
        db_item = add_test(name, payload["test"])
        test_db_id = db_item.id

    payload["result"] = req.result
    payload["context"] = req.context

    report = self_heal.attempt_self_heal(payload)

    report_saved = False
    if test_db_id is not None:
        try:
            accepted = report.get("accepted_candidate")
            add_repair(test_db_id, report, accepted_candidate=accepted)
            report_saved = True
        except Exception as e:
            logger.exception("Failed to save repair report: %s", e)
            report_saved = False

    resp = {
        "status": report.get("status", "error"),
        "accepted_index": report.get("accepted_index"),
        "accepted_candidate": report.get("accepted_candidate"),
        "accepted_result": report.get("accepted_result"),
        "candidates": report.get("candidates", []),
        "report_saved": report_saved,
    }
    return resp


@router.get("/tests")
def list_tests(limit: int = 100):
    """Return recent tests from DB."""
    return {"tests": get_tests(limit=limit)}


@router.get("/tests/{test_id}/runs")
def list_runs_for_test(test_id: int, limit: int = 100):
    """Return runs for a specific test."""
    return {"runs": get_runs(test_id=test_id, limit=limit)}


@router.get("/repairs")
def list_repairs(limit: int = 100):
    """Return recent repair reports."""
    return {"repairs": get_repairs(limit=limit)}


# -------------------------
# RL training endpoint
# -------------------------
def _run_rl_background(job_id: str, api_spec: Optional[Dict[str, Any]], timesteps: int):
    try:
        RL_JOBS[job_id]["status"] = "running"
        stats = rl_agent.run_quick_training(api_spec=api_spec, timesteps=timesteps)
        RL_JOBS[job_id]["status"] = "done"
        RL_JOBS[job_id]["result"] = stats
    except Exception as e:
        RL_JOBS[job_id]["status"] = "error"
        RL_JOBS[job_id]["result"] = {"error": str(e)}
        logger.exception("RL background job failed: %s", e)


@router.post("/rl/train", response_model=RLJobStatus)
def train_rl(background: bool = Query(False), timesteps: int = Query(1000), api_spec: Optional[Dict[str, Any]] = None):
    """
    Start an RL training run.
    - If background=false (default) the endpoint blocks until training completes and returns stats.
    - If background=true the training runs in a background thread and the endpoint returns a job id.
    """
    if background:
        job_id = uuid.uuid4().hex
        RL_JOBS[job_id] = {"status": "queued", "result": None}
        thread = threading.Thread(target=_run_rl_background, args=(job_id, api_spec, timesteps), daemon=True)
        thread.start()
        return {"job_id": job_id, "status": "queued", "result": None}
    else:
        stats = rl_agent.run_quick_training(api_spec=api_spec, timesteps=timesteps)
        return {"job_id": "sync", "status": "done", "result": stats}


@router.get("/rl/job/{job_id}", response_model=RLJobStatus)
def rl_job_status(job_id: str):
    job = RL_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job id not found")
    return {"job_id": job_id, "status": job.get("status", "unknown"), "result": job.get("result")}

