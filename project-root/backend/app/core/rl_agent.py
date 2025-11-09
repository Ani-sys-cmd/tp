# backend/app/core/rl_agent.py
"""
RL agent trainer utilities for ApiTestingEnv.

Provides:
- create_env(api_spec) -> gym.Env wrapped with Monitor
- train(model_name='PPO', env, timesteps, save_path) -> trains and saves model
- evaluate_model(model, env, n_eval_episodes) -> returns (mean_reward, std_reward)
- load_model(path) -> returns loaded SB3 model

Defaults use PPO with an MLP policy (stable-baselines3).
Configuration may be read from environment variables for quick tweaks.
"""

from __future__ import annotations

import os
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

# stable-baselines3
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# gym/env
from gymnasium import Env

from app.core.rl_env import ApiTestingEnv

logger = logging.getLogger(__name__)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(h)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

# Default config (can be overridden via env)
DEFAULT_RL_ALGO = os.getenv("RL_ALGO", "PPO")  # PPO or DQN
DEFAULT_TIMESTEPS = int(os.getenv("RL_TIMESTEPS", "2000"))
DEFAULT_SAVE_DIR = os.getenv("RL_SAVE_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models")))
DEFAULT_EVAL_EPISODES = int(os.getenv("RL_EVAL_EPISODES", "8"))
RL_DEVICE = os.getenv("RL_DEVICE", "cpu")  # 'cpu' or 'cuda'

os.makedirs(DEFAULT_SAVE_DIR, exist_ok=True)


# -------------------------
# Environment helpers
# -------------------------
def create_env(api_spec: Optional[Dict[str, Any]] = None) -> Env:
    """
    Create a monitored environment (Monitor wrapper) and return it.
    Use DummyVecEnv + VecNormalize if desired by wrapping outside.
    """
    def _make():
        env = ApiTestingEnv(api_spec=api_spec)
        # Monitor expects gym.Env; ApiTestingEnv is gymnasium.Env - it works in most cases
        return Monitor(env)
    venv = DummyVecEnv([_make])
    # Optionally normalize observations & rewards to stabilize learning
    # VecNormalize can be turned off if it causes confusion; for small toy envs it's okay.
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
    return venv


# -------------------------
# Training / evaluation
# -------------------------
def train(model_name: str = "PPO", env: Optional[Env] = None, timesteps: int = DEFAULT_TIMESTEPS, save_path: Optional[str] = None, **kwargs) -> Tuple[str, Any]:
    """
    Train an RL agent.
    - model_name: 'PPO' or 'DQN'
    - env: vectorized environment (if None, create default with ApiTestingEnv())
    - timesteps: number of timesteps to learn
    - save_path: directory or file path to save the model (if None, a default path is used)
    - kwargs: passed to the model constructor (policy kwargs etc.)

    Returns: (saved_model_path, model)
    """
    if env is None:
        env = create_env()

    algo = (model_name or DEFAULT_RL_ALGO).upper()
    model = None

    if algo == "PPO":
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=None, device=RL_DEVICE, **kwargs)
    elif algo == "DQN":
        # DQN expects non-vectorized env; but stable-baselines3 accepts VecEnv for DQN too
        model = DQN("MlpPolicy", env, verbose=1, device=RL_DEVICE, **kwargs)
    else:
        raise ValueError(f"Unsupported RL algorithm: {algo}")

    logger.info("Starting training: algo=%s timesteps=%s device=%s", algo, timesteps, RL_DEVICE)
    model.learn(total_timesteps=int(timesteps))
    # ensure save directory exists
    save_dir = save_path or DEFAULT_SAVE_DIR
    os.makedirs(os.path.dirname(save_dir) if save_dir.endswith(".zip") else save_dir, exist_ok=True)

    model_file = save_path or os.path.join(save_dir, f"{algo.lower()}_model.zip")
    logger.info("Saving model to %s", model_file)
    model.save(model_file)
    # If using VecNormalize, save normalization statistics too
    try:
        if hasattr(env, "save"):
            norm_path = os.path.join(save_dir, f"{algo.lower()}_vecnormalize.pkl")
            env.save(norm_path)
            logger.info("Saved VecNormalize to %s", norm_path)
    except Exception:
        logger.debug("Could not save VecNormalize stats (non-fatal).")

    return model_file, model


def evaluate(model, env: Optional[Env] = None, n_eval_episodes: int = DEFAULT_EVAL_EPISODES) -> Tuple[float, float]:
    """
    Evaluate a trained model on the environment and return (mean_reward, std_reward).
    env should be a non-vectorized env or a vectorized env with DummyVecEnv.
    """
    if env is None:
        # create a fresh env for evaluation (non-normalized to get raw rewards)
        eval_env = create_env()
    else:
        eval_env = env

    logger.info("Evaluating model for %d episodes...", n_eval_episodes)
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=int(n_eval_episodes), render=False, warn=True)
    logger.info("Evaluation: mean_reward=%.3f std=%.3f", mean_reward, std_reward)
    return mean_reward, std_reward


def load_model(path: str, algo: Optional[str] = None, env: Optional[Env] = None):
    """
    Load a saved model. If env is provided, it will be set on the model for continuing training/evaluation.
    """
    algo = (algo or DEFAULT_RL_ALGO).upper()
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    if algo == "PPO":
        model = PPO.load(path, device=RL_DEVICE)
    elif algo == "DQN":
        model = DQN.load(path, device=RL_DEVICE)
    else:
        raise ValueError(f"Unsupported algo for loading: {algo}")
    if env is not None:
        model.set_env(env)
    return model


# -------------------------
# Convenience wrappers
# -------------------------
def run_quick_training(api_spec: Optional[Dict[str, Any]] = None, timesteps: Optional[int] = None) -> Dict[str, Any]:
    """
    Quick helper used by scripts / endpoints to run a short training session and return stats.
    Saves model to DEFAULT_SAVE_DIR and returns summary dict.
    """
    total_ts = int(timesteps or DEFAULT_TIMESTEPS)
    env = create_env(api_spec)
    model_file, model = train(model_name=os.getenv("RL_ALGO", DEFAULT_RL_ALGO), env=env, timesteps=total_ts)
    mean_r, std_r = evaluate(model, env=env, n_eval_episodes=int(os.getenv("RL_EVAL_EPISODES", DEFAULT_EVAL_EPISODES)))
    return {"model_file": model_file, "mean_reward": float(mean_r), "std_reward": float(std_r), "timesteps": total_ts}


# -------------------------
# CLI (quick-run)
# -------------------------
if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", "-t", type=int, default=DEFAULT_TIMESTEPS)
    ap.add_argument("--algo", type=str, default=os.getenv("RL_ALGO", DEFAULT_RL_ALGO))
    ap.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES)
    ap.add_argument("--save-dir", type=str, default=DEFAULT_SAVE_DIR)
    args = ap.parse_args()

    logger.info("Running quick RL training (algo=%s)", args.algo)
    model_file, model = train(model_name=args.algo, env=None, timesteps=args.timesteps, save_path=os.path.join(args.save_dir, f"{args.algo.lower()}_model.zip"))
    mean_r, std_r = evaluate(model, env=None, n_eval_episodes=args.eval_episodes)
    print(json.dumps({"model_file": model_file, "mean_reward": mean_r, "std_reward": std_r, "timesteps": args.timesteps}, indent=2))
