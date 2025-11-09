# backend/app/db.py
"""
Simple SQLite DB layer using SQLAlchemy.

Models:
- TestCase: stores generated test JSON
- TestRun: stores execution result JSON for a test
- Repair: stores repair attempts and accepted repair info

Public helpers:
- init_db()
- add_test(name: str, test_json: dict) -> TestCase
- add_run(test_id: int, result_json: dict) -> TestRun
- add_repair(test_id: int, repair_report: dict) -> Repair
- get_tests(), get_runs(test_id=None), get_repairs(test_id=None)

This module keeps dependencies minimal (SQLAlchemy is required).
"""

from __future__ import annotations

import os
import json
import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
)
from sqlalchemy.orm import declarative_base, scoped_session, sessionmaker, relationship

# Configurable DB path
DEFAULT_DB = os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "app.db"))
DB_PATH = os.getenv("SQLITE_PATH", DEFAULT_DB)
# Ensure parent dir exists
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

# SQLAlchemy setup
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = scoped_session(sessionmaker(bind=engine, autocommit=False, autoflush=False))
Base = declarative_base()


# -------------------------
# Models
# -------------------------
class TestCase(Base):
    __tablename__ = "tests"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(256), nullable=False)
    json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    runs = relationship("TestRun", back_populates="test", cascade="all, delete-orphan")
    repairs = relationship("Repair", back_populates="test", cascade="all, delete-orphan")


class TestRun(Base):
    __tablename__ = "runs"
    id = Column(Integer, primary_key=True, index=True)
    test_id = Column(Integer, ForeignKey("tests.id"), nullable=False)
    result_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    test = relationship("TestCase", back_populates="runs")


class Repair(Base):
    __tablename__ = "repairs"
    id = Column(Integer, primary_key=True, index=True)
    test_id = Column(Integer, ForeignKey("tests.id"), nullable=False)
    report_json = Column(Text, nullable=False)  # the full self-heal report
    accepted_candidate_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    test = relationship("TestCase", back_populates="repairs")


# -------------------------
# DB helpers
# -------------------------
def init_db() -> None:
    """Create tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def _serialize(obj: Any) -> str:
    """Serialize a Python object to JSON (compact)."""
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return json.dumps({"error": "serialization_failed", "repr": repr(obj)})


def add_test(name: str, test_json: Dict[str, Any]) -> TestCase:
    """Insert a test case and return the DB object."""
    db = SessionLocal()
    try:
        t = TestCase(name=name, json=_serialize(test_json))
        db.add(t)
        db.commit()
        db.refresh(t)
        return t
    finally:
        db.close()


def add_run(test_id: int, result_json: Dict[str, Any]) -> TestRun:
    """Attach an execution run to a test."""
    db = SessionLocal()
    try:
        r = TestRun(test_id=test_id, result_json=_serialize(result_json))
        db.add(r)
        db.commit()
        db.refresh(r)
        return r
    finally:
        db.close()


def add_repair(test_id: int, repair_report: Dict[str, Any], accepted_candidate: Optional[Dict[str, Any]] = None) -> Repair:
    """Store a repair report and optional accepted candidate."""
    db = SessionLocal()
    try:
        rep = Repair(
            test_id=test_id,
            report_json=_serialize(repair_report),
            accepted_candidate_json=_serialize(accepted_candidate) if accepted_candidate is not None else None,
        )
        db.add(rep)
        db.commit()
        db.refresh(rep)
        return rep
    finally:
        db.close()


def get_tests(limit: int = 100) -> List[Dict[str, Any]]:
    """Return recent tests as dicts."""
    db = SessionLocal()
    try:
        rows = db.query(TestCase).order_by(TestCase.created_at.desc()).limit(limit).all()
        return [{"id": r.id, "name": r.name, "json": json.loads(r.json), "created_at": r.created_at.isoformat()} for r in rows]
    finally:
        db.close()


def get_runs(test_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
    db = SessionLocal()
    try:
        q = db.query(TestRun).order_by(TestRun.created_at.desc())
        if test_id is not None:
            q = q.filter(TestRun.test_id == test_id)
        rows = q.limit(limit).all()
        return [{"id": r.id, "test_id": r.test_id, "result": json.loads(r.result_json), "created_at": r.created_at.isoformat()} for r in rows]
    finally:
        db.close()


def get_repairs(test_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
    db = SessionLocal()
    try:
        q = db.query(Repair).order_by(Repair.created_at.desc())
        if test_id is not None:
            q = q.filter(Repair.test_id == test_id)
        rows = q.limit(limit).all()
        out = []
        for r in rows:
            out.append({
                "id": r.id,
                "test_id": r.test_id,
                "report": json.loads(r.report_json),
                "accepted_candidate": json.loads(r.accepted_candidate_json) if r.accepted_candidate_json else None,
                "created_at": r.created_at.isoformat()
            })
        return out
    finally:
        db.close()


# -------------------------
# Quick CLI for init/test
# -------------------------
if __name__ == "__main__":
    print("Initializing DB at:", DB_PATH)
    init_db()
    print("Adding a sample test...")
    t = add_test("sample", {"test_name": "sample", "method": "GET", "path": "/", "payload": None, "assertions":[{"type":"status_code","value":200}]})
    print("Inserted test id:", t.id)
    print("Adding a run for the test...")
    r = add_run(t.id, {"status": 200, "passed": True})
    print("Inserted run id:", r.id)
    print("All tests:", get_tests())
