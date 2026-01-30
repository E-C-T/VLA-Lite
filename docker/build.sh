#!/usr/bin/env bash
set -euo pipefail
set -x

IMAGE_NAME="${IMAGE_NAME:-vla-lite-dev}"
DOCKERFILE="${DOCKERFILE:-Dockerfile.train}"

export DOCKER_BUILDKIT=1
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"

# Build context staging: docker/src/vla_lite (copy repo into it)
STAGE_DIR="${DIR}/src"
CTX_DIR="${STAGE_DIR}/vla_lite"

rm -rf "${STAGE_DIR}"
mkdir -p "${CTX_DIR}"

rsync -a --delete \
  --exclude ".git" \
  --exclude ".venv" \
  --exclude "__pycache__" \
  --exclude ".mypy_cache" \
  --exclude ".pytest_cache" \
  --exclude "docker/src" \
  "${DIR}/../" "${CTX_DIR}/"

# Pass-through extra docker build args
docker_args=()
for arg in "$@"; do
  case "$arg" in
    --fix) ;;                 # ignore script-only flags
    *) docker_args+=("$arg") ;;
  esac
done

docker build "${docker_args[@]}" \
  -f "${DIR}/${DOCKERFILE}" \
  --network host \
  -t "${IMAGE_NAME}" \
  "${CTX_DIR}"

echo "Image ${IMAGE_NAME} BUILT SUCCESSFULLY"
rm -rf "${STAGE_DIR}"
