#!/usr/bin/env bash
set -euo pipefail
GS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec bash "$GS_ROOT/scripts/python.sh" -m go2_gs_image_nav.gsnav.live_sim "$@"
