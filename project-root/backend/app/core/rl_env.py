# backend/app/core/rl_env.py
"""
ApiTestingEnv - a lightweight Gymnasium environment for API testing.

Action space (Discrete):
    action = endpoint_index * num_mutations + mutation_index

Observation (Box, shape=(4,)):
    [ coverage_fraction (0..1),
      last_status_norm (0..1),        # status code mapped to 0..1 (100->0.0, 599->1.0)
      last_elapsed_clipped (0..1),    # response time clipped to a max and normalized
      steps_remaining_frac (0..1) ]

Reward:
    +1.0  for hitting a new endpoint (coverage)
    +REWARD_BUG for encountering server errors (status >= 500)
    -0.01 * elapsed_seconds (small penalty for slowness)
    0.0 otherwise

Episode termination:
    - when max_steps reached
    - OR when full coverage (all endpoints) achieved

Notes:
- The environment expects api_spec of the form:
  {"base_url": "...", "endpoints": [ {"path": "/users", "method":"POST", "sample_payload": {...}}, ... ] }
  Only 'path' and 'method' are required; sample_payload is optional and is used for heuristic payload generation.
- This env calls app.core.test_executor.run_test(...) to execute requests, so ensure that module is present.
"""

from __future__ import annotations

import os
import math
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from app.core.test_executor import run_test

logger = logging.getLogger(__name__)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(ch)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

# Configuration via environment variables
MAX_STEPS = int(os.getenv("RL_MAX_STEPS", "20"))
NUM_MUTATIONS = int(os.getenv("RL_NUM_MUTATIONS", "4"))  # e.g., valid, missing_field, wrong_type, boundary
REWARD_BUG = float(os.getenv("RL_REWARD_BUG", "5.0"))
REWARD_COVERAGE = float(os.getenv("RL_REWARD_COVERAGE", "1.0"))
MAX_ELAPSED = float(os.getenv("RL_MAX_ELAPSED", "5.0"))  # used for normalizing elapsed seconds in observation


def _status_code_to_norm(status: int) -> float:
    """Map HTTP status 100..599 to 0.0..1.0 range, unknown -> 0.0"""
    try:
        s = int(status)
        s_clamped = max(100, min(599, s))
        return (s_clamped - 100.0) / (599.0 - 100.0)
    except Exception:
        return 0.0


def _elapsed_to_norm(elapsed: float) -> float:
    """Clip and normalize elapsed to 0..1 using MAX_ELAPSED."""
    try:
        if elapsed is None:
            return 0.0
        return min(1.0, float(elapsed) / float(MAX_ELAPSED))
    except Exception:
        return 0.0


class ApiTestingEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, api_spec: Optional[Dict[str, Any]] = None, max_steps: Optional[int] = None):
        super().__init__()
        # Basic API spec shape: {"base_url": "...", "endpoints": [ {"path":"/users","method":"POST","sample_payload":{...}}, ... ]}
        self.api_spec = api_spec or {"base_url": "http://localhost:9000", "endpoints": [{"path": "/users", "method": "POST"}]}
        self.base_url = self.api_spec.get("base_url", "").rstrip("/")
        self.endpoints: List[Dict[str, Any]] = self.api_spec.get("endpoints", [])
        if not isinstance(self.endpoints, list):
            raise ValueError("api_spec['endpoints'] must be a list")

        self.num_endpoints = max(1, len(self.endpoints))
        self.num_mutations = NUM_MUTATIONS
        self.action_space = spaces.Discrete(self.num_endpoints * self.num_mutations)

        # Observation: 4 floats as explained above
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)

        self.max_steps = int(max_steps or MAX_STEPS)
        self.reset()

    # -------------------------
    # Internal helpers
    # -------------------------
    def _make_payload(self, endpoint: Dict[str, Any], mutation_type: int) -> Any:
        """
        Heuristic payload generator + mutation operator.
        mutation_type mapping:
            0 -> "valid" : use sample_payload if available, else a minimal object
            1 -> "missing_field" : remove a field from payload
            2 -> "wrong_type" : change a field to wrong type
            3 -> "boundary" : very large/small values or empty string
        """
        sample = endpoint.get("sample_payload")
        if sample is None:
            # default small payload
            sample = {"name": "testuser", "email": "test@example.com"}

        # Work on a shallow copy
        payload = dict(sample) if isinstance(sample, dict) else sample

        try:
            if mutation_type == 0:
                return payload
            keys = list(payload.keys()) if isinstance(payload, dict) else []
            if mutation_type == 1 and keys:
                # remove a field
                payload.pop(keys[0], None)
                return payload
            if mutation_type == 2 and keys:
                # wrong type: turn first field to an integer (if string)
                k = keys[0]
                v = payload.get(k)
                if isinstance(v, str):
                    payload[k] = 12345
                else:
                    payload[k] = "wrong_type"
                return payload
            if mutation_type == 3 and keys:
                # boundary: set to empty string or very large number
                k = keys[0]
                v = payload.get(k)
                if isinstance(v, (int, float)):
                    payload[k] = 10 ** 9
                else:
                    payload[k] = ""
                return payload
        except Exception:
            # fallback to original payload on any error
            return payload
        return payload

    def _build_test_from_action(self, action: int) -> Dict[str, Any]:
        ep_idx = int(action) // self.num_mutations
        mut = int(action) % self.num_mutations
        ep_idx = max(0, min(ep_idx, self.num_endpoints - 1))
        endpoint = self.endpoints[ep_idx]
        method = endpoint.get("method", "GET").upper()
        path = endpoint.get("path", "/")
        payload = None if method in ("GET", "DELETE") else self._make_payload(endpoint, mut)
        test_name = f"rl_ep{ep_idx}_mut{mut}"
        assertions = [{"type": "status_code", "value": 200}]
        # you can set different assertion expectations for POST/CREATE endpoints if you want
        if method in ("POST", "PUT", "PATCH"):
            # common expectation: resource created/accepted (201 or 200); leave 200 by default
            assertions = [{"type": "status_code", "value": 201}]
        return {"test_name": test_name, "method": method, "path": path, "payload": payload, "assertions": assertions}

    def _get_observation(self) -> np.ndarray:
        coverage_frac = len(self.coverage) / max(1, self.num_endpoints)
        last_status_norm = _status_code_to_norm(self.last_status or 0)
        last_elapsed_norm = _elapsed_to_norm(self.last_elapsed or 0.0)
        steps_remaining_frac = max(0.0, 1.0 - (self.current_step / float(self.max_steps)))
        obs = np.array([coverage_frac, last_status_norm, last_elapsed_norm, steps_remaining_frac], dtype=np.float32)
        return obs

    # -------------------------
    # Gym interface
    # -------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        self.current_step = 0
        self.coverage = set()
        self.last_status = None
        self.last_elapsed = 0.0
        self.last_result: Optional[Dict[str, Any]] = None
        # Optionally allow passing a new api_spec via options
        if options and "api_spec" in options:
            self.api_spec = options["api_spec"]
            self.base_url = self.api_spec.get("base_url", "").rstrip("/")
            self.endpoints = self.api_spec.get("endpoints", [])
            self.num_endpoints = max(1, len(self.endpoints))
            self.action_space = spaces.Discrete(self.num_endpoints * self.num_mutations)
        obs = self._get_observation()
        return obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute action: build a test, run it, compute reward, update state.
        Returns (obs, reward, terminated, truncated, info)
        """
        self.current_step += 1
        info: Dict[str, Any] = {}

        test = self._build_test_from_action(action)
        try:
            result = run_test(test)
        except Exception as e:
            # treat errors as failed runs with status 0
            logger.exception("Error running test in RL env: %s", e)
            result = {"status": 0, "body": str(e), "elapsed": 0.0, "passed": False}

        # update last response metrics
        self.last_status = int(result.get("status", 0) or 0)
        self.last_elapsed = float(result.get("elapsed", 0.0) or 0.0)
        self.last_result = result

        reward = 0.0
        # reward for uncovering a new endpoint (coverage)
        path = test.get("path")
        if path not in self.coverage:
            self.coverage.add(path)
            reward += REWARD_COVERAGE

        # reward bug discovery (5xx)
        status = result.get("status", 0) or 0
        if status >= 500:
            reward += REWARD_BUG

        # small penalty for slowness
        reward -= 0.01 * self.last_elapsed

        termination = False
        truncated = False

        # termination conditions
        if self.current_step >= self.max_steps:
            termination = True
        # optional early stop if full coverage reached
        if len(self.coverage) >= self.num_endpoints:
            termination = True

        obs = self._get_observation()
        info["test"] = test
        info["result"] = result
        info["coverage"] = list(self.coverage)
        info["current_step"] = self.current_step

        return obs, float(reward), bool(termination), bool(truncated), info

    def render(self, mode: str = "human") -> None:
        # minimal render for debugging
        print(f"[RL_ENV] step={self.current_step}/{self.max_steps} coverage={len(self.coverage)}/{self.num_endpoints} last_status={self.last_status} last_elapsed={self.last_elapsed:.3f}")

    def close(self) -> None:
        # nothing special to close
        pass


# -------------------------
# Quick smoke test when run directly
# -------------------------
if __name__ == "__main__":
    import time
    # Small demo api_spec for local mock server
    api_spec_demo = {
        "base_url": "http://localhost:9000",
        "endpoints": [
            {"path": "/users", "method": "POST", "sample_payload": {"name": "Alice", "email": "alice@example.com"}},
            {"path": "/users/9999", "method": "GET"}
        ]
    }
    env = ApiTestingEnv(api_spec=api_spec_demo, max_steps=6)
    obs, _ = env.reset()
    print("Initial obs:", obs)
    for a in range(env.action_space.n):
        o, r, t, tr, info = env.step(a)
        print("action", a, "reward", r, "terminated", t, "info.result.status", info["result"].get("status"))
        env.render()
        if t:
            break
    env.close()
