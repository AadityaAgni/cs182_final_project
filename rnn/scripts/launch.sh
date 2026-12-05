#!/usr/bin/env bash
# Launch a sweep on Modal T4 GPUs; forwards flags to rnn/train.py.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run modal run --detach rnn/train.py "$@"
