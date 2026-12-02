#!/usr/bin/env bash
set -euo pipefail
umask 077
export TZ=CST-8 OMNI_KIT_ACCEPT_EULA=YES NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
export ROBODOJO_PROBE_SINGLE_GPU=1 ROBODOJO_PROBE_AUTO_RENDER=1
: "${MATRIX_RLINF_ROOT:?}" "${MATRIX_RUNTIME_ROOT:?}" "${MATRIX_CONFIG_PATH:?}"
: "${ROBODOJO_ASSETS_ROOT:?}" "${MATRIX_OUTPUT:?}" "${MATRIX_PYTHON:?}"
: "${SFT80000_WRAPPER:?}" "${SFT80000_WRAPPER_SHA256:?}"
: "${SFT80000_MODEL_SOURCE:?}" "${SFT80000_MODEL_SHA:?}" "${SFT80000_CHECKPOINT:?}"
export SFT80000_BATCH_SIZE="${SFT80000_BATCH_SIZE:-4}"
export SFT80000_VELOCITY_GRAPH="${SFT80000_VELOCITY_GRAPH:-1}"
[[ "$SFT80000_VELOCITY_GRAPH" == 0 || "$SFT80000_VELOCITY_GRAPH" == 1 ]]
[[ -f "$MATRIX_CONFIG_PATH" && -d "$ROBODOJO_ASSETS_ROOT/Assets" && -f "$SFT80000_CHECKPOINT/model.safetensors" ]]
[[ -f "$MATRIX_RLINF_ROOT/rlinf/__init__.py" && -f "$MATRIX_RUNTIME_ROOT/robodojo_runtime/__init__.py" ]]
[[ -f "$SFT80000_WRAPPER" && -d "$SFT80000_MODEL_SOURCE" ]]
command -v -- "$MATRIX_PYTHON" >/dev/null
[[ ! -e "$MATRIX_OUTPUT" ]] || { echo 'Output already exists; select a new directory' >&2; exit 2; }
mkdir -m 700 -p "$MATRIX_OUTPUT"
export MOCK_OUTPUT="$MATRIX_OUTPUT" ROBODOJO_SOURCE_ROOT="$MATRIX_RUNTIME_ROOT/robodojo_runtime/_source"
export REPO_PATH="$MATRIX_RLINF_ROOT" RLINF_ROOT="$MATRIX_RLINF_ROOT" RLINF_EXT_MODULE=sft80000_ext
adapter="$(cd "$(dirname "$0")" && pwd)"
source "$adapter/allocator_env.sh"
configure_sft80000_allocator
if [[ -v SFT80000_MALLOC_ARENA_MAX ]]; then
  [[ -f "$MATRIX_RUNTIME_ROOT/robodojo_runtime/arena_exec_audit.py" ]] || {
    echo 'Selected runtime lacks allocator exec audit' >&2; exit 2;
  }
  printf 'MALLOC_ARENA_MAX=%s\n' "$MALLOC_ARENA_MAX" > "$MATRIX_OUTPUT/allocator-env.txt"
fi
if [[ -v SFT80000_UJITSO_CACHE_DIR ]]; then
  [[ -f "$MATRIX_RUNTIME_ROOT/robodojo_runtime/physx_cache_audit.py" ]] || {
    echo 'Selected runtime lacks PhysX cache audit' >&2; exit 2;
  }
  export ROBODOJO_EXPECT_UJITSO_CACHE_DIR="$SFT80000_UJITSO_CACHE_DIR"
  if [[ "${SFT80000_MULTINODE:-0}" == 1 && -n "${ROBODOJO_PHYSX_CACHE_AUDIT_DIR:-}" ]]; then
    [[ -d "$ROBODOJO_PHYSX_CACHE_AUDIT_DIR" ]]
  else
    export ROBODOJO_PHYSX_CACHE_AUDIT_DIR="$MATRIX_OUTPUT/physx-cache-settings"
    mkdir -m 700 "$ROBODOJO_PHYSX_CACHE_AUDIT_DIR"
  fi
fi
export PYTHONPATH="$adapter"${MATRIX_TRITON_OVERLAY:+:"$MATRIX_TRITON_OVERLAY"}:"$MATRIX_RUNTIME_ROOT":"$MATRIX_RLINF_ROOT"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/rds-sft80000-$$}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/rds-sft80000-triton}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export NCCL_MIN_NCHANNELS=1 NCCL_ALGO=Ring NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0
if [[ "${SFT80000_MULTINODE:-0}" == 1 ]]; then
  : "${RAY_ADDRESS:?multi-node mode requires an existing Ray cluster}"
  : "${RLINF_COMM_NET_DEVICES:?multi-node mode requires an inter-node interface}"
  export SFT80000_NODE_COUNT="${SFT80000_NODE_COUNT:-2}"
  [[ "$SFT80000_NODE_COUNT" == 2 || "$SFT80000_NODE_COUNT" == 8 ]]
  reports=()
  for ((rank=0;rank<SFT80000_NODE_COUNT;rank++)); do
    key="SFT80000_NODE${rank}_REPORT"
    reports+=("${!key:?missing node preflight report}")
  done
  : "${SFT80000_PREFLIGHT_VALIDATOR:?multi-node mode requires the audited preflight validator}"
  : "${SFT80000_PREFLIGHT_VALIDATOR_SHA256:?preflight validator hash required}"
  : "${SFT80000_MIN_NODE_GIB:?explicit node memory budget required}"
  : "${SFT80000_WORKLOAD_GIB:?explicit per-node workload budget required}"
  : "${SFT80000_CGROUP_MAX_RATIO:?explicit cgroup guard ratio required}"
  : "${SFT80000_EXPECTED_GPU_NAME:?explicit GPU model required}"
  : "${SFT80000_JOB_ID:?current provider job ID required}"
  [[ "$RLINF_COMM_NET_DEVICES" =~ ^[A-Za-z0-9_.-]+$ && "$RLINF_COMM_NET_DEVICES" != lo ]] || {
    echo 'Multi-node mode requires one non-loopback network interface' >&2; exit 2;
  }
  [[ "${SFT80000_STAGGER_INIT:-0}" == 1 ]] || { echo 'Multi-node mode requires per-node memory guards' >&2; exit 2; }
  [[ "${SFT80000_SMOKE:-0}" == 0 ]] || { echo 'Multi-node mode is not a single-GPU smoke' >&2; exit 2; }
  [[ "$SFT80000_VELOCITY_GRAPH" == 0 && "$SFT80000_BATCH_SIZE" == 4 ]] || {
    echo 'Multi-node experiment requires eager B4 inference' >&2; exit 2;
  }
  [[ "$(sha256sum "$SFT80000_PREFLIGHT_VALIDATOR" | cut -d ' ' -f 1)" == "$SFT80000_PREFLIGHT_VALIDATOR_SHA256" ]] || {
    echo 'Preflight validator hash mismatch' >&2; exit 2;
  }
  validator_shape=()
  if [[ -n "${SFT80000_EXPECTED_HOST_GIB:-}" ]]; then
    [[ "$SFT80000_NODE_COUNT" == 8 && "$SFT80000_EXPECTED_HOST_GIB" =~ ^[1-9][0-9]*$ ]]
    : "${SFT80000_HOST_MONITOR_DIR:?physical host monitor required}"
    [[ -f "$SFT80000_HOST_MONITOR_DIR/host_memory.py" ]]
    export PYTHONPATH="$PYTHONPATH:$SFT80000_HOST_MONITOR_DIR"
    validator_shape+=(--max-pods-per-host 4 --physical-reserve-gib 96)
  fi
  if [[ "$SFT80000_NODE_COUNT" == 8 ]]; then validator_shape+=(--expected-nodes 8); fi
  "$MATRIX_PYTHON" "$SFT80000_PREFLIGHT_VALIDATOR" "${validator_shape[@]}" "${reports[@]}" \
    --workload-gib "$SFT80000_WORKLOAD_GIB" --guard-ratio "$SFT80000_CGROUP_MAX_RATIO" \
    --minimum-limit-gib "$SFT80000_MIN_NODE_GIB" --expected-gpu-name "$SFT80000_EXPECTED_GPU_NAME" --job-id "$SFT80000_JOB_ID" \
    > "$MATRIX_OUTPUT/multinode-preflight.json"
  "$MATRIX_PYTHON" - "${reports[@]}" "$RAY_ADDRESS" "$RLINF_COMM_NET_DEVICES" <<'PYNETWORK'
import json,sys
for path in sys.argv[1:-2]:
    report=json.load(open(path,encoding='utf-8'))
    if f"{report['head_address']}:{report['head_port']}" != sys.argv[-2] or report['comm_device'] != sys.argv[-1]:
        raise RuntimeError('Ray address or network interface differs from current node preflight')
PYNETWORK
  export NCCL_SOCKET_IFNAME="$RLINF_COMM_NET_DEVICES"
  export RLINF_REQUIRE_EXTERNAL_RAY=1 RLINF_CLUSTER_WAIT_TIMEOUT_S="${RLINF_CLUSTER_WAIT_TIMEOUT_S:-120}"
else
  export NCCL_SOCKET_IFNAME=lo
  unset RAY_ADDRESS
fi
unset CUDA_LAUNCH_BLOCKING ROBODOJO_CANDIDATE_CAMERA_DIAGNOSTICS
if [[ "${SFT80000_SMOKE:-0}" == 1 ]]; then
  : "${SFT80000_SMOKE_GPU:?explicit GPU index required for smoke}"
  export CUDA_VISIBLE_DEVICES="$SFT80000_SMOKE_GPU"
else
  unset CUDA_VISIBLE_DEVICES
fi
mkdir -p "$RAY_TMPDIR"
for repo in "$MATRIX_RLINF_ROOT" "$MATRIX_RUNTIME_ROOT" "$SFT80000_MODEL_SOURCE"; do
  commit=$(git -C "$repo" rev-parse --verify 'HEAD^{commit}')
  status=$(git -C "$repo" status --porcelain)
  [[ -z "$status" ]] || { echo "Dirty source: $repo" >&2; exit 3; }
  printf 'source=%s commit=%s\n' "$repo" "$commit" >> "$MATRIX_OUTPUT/sources.txt"
done
[[ "$(git -C "$SFT80000_MODEL_SOURCE" rev-parse HEAD)" == "$SFT80000_MODEL_SHA" ]]
[[ "$(sha256sum "$SFT80000_WRAPPER" | cut -d ' ' -f 1)" == "$SFT80000_WRAPPER_SHA256" ]]
if [[ "${SFT80000_SMOKE:-0}" == 1 ]]; then
  uuid=$(nvidia-smi -i "$SFT80000_SMOKE_GPU" --query-gpu=uuid --format=csv,noheader,nounits)
  processes=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits)
  if grep -Fxq -- "$uuid" <<< "$processes"; then
    echo "Smoke GPU $SFT80000_SMOKE_GPU already has compute processes" >&2; exit 3
  fi
else
  if [[ "${SFT80000_MULTINODE:-0}" == 1 ]]; then
    indices=$(timeout 10s nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
    [[ "$(printf '%s\n' "$indices" | sort -n | tr -d ' \r')" == "$(seq 0 $((8 / SFT80000_NODE_COUNT - 1)))" ]] || {
      echo 'Head GPU count differs from configured topology' >&2; exit 2;
    }
    processes=$(timeout 10s nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    [[ -z "$(printf '%s' "$processes" | tr -d '[:space:]')" ]] || {
      echo 'Multi-node head has existing GPU compute processes' >&2; exit 3;
    }
  else
    bash "$adapter/idle_check.sh"
  fi
fi
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 5 > "$MATRIX_OUTPUT/gpu-samples.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
"$MATRIX_PYTHON" "$adapter/sft80000_driver.py"
