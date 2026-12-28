#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
exec python measure.py "$@"
