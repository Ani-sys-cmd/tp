#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python -c "from app.core.rl_agent import run_quick_training; print(run_quick_training(None, timesteps=500))"
