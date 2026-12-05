#!/usr/bin/env bash
# Usage: rnn/experiments/launch.sh <gpu> <run_name> [train flags...]
# Runs rnn.train detached; log at rnn/runs/<run_name>.log. Shared H=128 defaults below.
set -e
gpu=$1; name=$2; shift 2
cd "$(dirname "$0")/../.."
nohup setsid uv run python -u -m rnn.train --d-hidden 128 --max-steps 5000 --orth-dtype float16 \
  --device cuda:$gpu --run-name "$name" "$@" > rnn/runs/$name.log 2>&1 &
echo "launched $name on cuda:$gpu (pid $!)"
