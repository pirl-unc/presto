#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MODAL_IMAGE_BUILDER_VERSION=2025.06 PRESTO_MODAL_GPU='H100!'
exec python launch.py "$@"
