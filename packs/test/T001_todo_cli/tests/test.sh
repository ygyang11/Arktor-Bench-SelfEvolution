#!/bin/bash
# checks.py (programmatic) + quality.toml (LLM judge), combined by reward.toml,
# written by Harbor's rewardkit to /logs/verifier/reward.json.
set -euo pipefail
mkdir -p /logs/verifier
# rewardkit takes any litellm >= 1.83; pinned to the one Harbor's tasks lock with it.
uvx --python 3.12 --from harbor-rewardkit==0.2.4 --with litellm==1.106.2 \
    rewardkit /tests --workspace /app
