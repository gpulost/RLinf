#!/usr/bin/env bash
set -euo pipefail
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo 'GPU compute PID remains' >&2
  exit 1
fi
if ps -eo args= | grep -E '[r]ay::(EnvGroup|RolloutGroup|RoboDojoProcess)' >/dev/null; then
  echo 'Matrix Ray worker remains' >&2
  exit 1
fi
