#!/usr/bin/env bash
# Unknown GPU state is never treated as idle.
set -u
if ! indices=$(timeout 10s nvidia-smi --query-gpu=index --format=csv,noheader,nounits); then
  echo 'GPU enumeration failed or timed out; refusing to run' >&2
  exit 2
fi
if [ "$(printf '%s\n' "$indices" | sort -n | tr -d ' \r')" != "$(printf '0\n1\n2\n3\n4\n5\n6\n7')" ]; then
  echo 'Expected exactly GPU indices 0 through 7; refusing to run' >&2
  exit 2
fi
if ! processes=$(timeout 10s nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader); then
  echo 'GPU process query failed or timed out; refusing to run' >&2
  exit 2
fi
if [ -n "$(printf '%s' "$processes" | tr -d '[:space:]')" ]; then
  printf 'GPU compute processes remain; refusing to run:\n%s\n' "$processes" >&2
  exit 3
fi
if ! workers=$(ps -eo stat=,args=); then
  echo 'Cannot check remaining Ray workers' >&2
  exit 2
fi
if awk '$1 !~ /^Z/ && $2 ~ /^ray::(EnvGroup|RolloutGroup|RoboDojoProcess)/ {found=1} END {exit !found}' <<< "$workers"; then
  echo 'Matrix Ray worker remains' >&2
  exit 3
fi
