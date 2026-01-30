#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-vla-lite-dev}"

# Repo root = parent of docker/
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Allow passing extra docker args, e.g.:
#   bash docker/run.sh --net host
docker run -it --rm --gpus all \
  -v "${REPO_ROOT}:/workspace/vla-lite" \
  -w /workspace/vla-lite \
  "$@" \
  "${IMAGE_NAME}" \
  /bin/bash
