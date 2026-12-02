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
  export ROBODOJO_PHYSX_CACHE_AUDIT_DIR="$MATRIX_OUTPUT/physx-cache-settings"
  mkdir -m 700 "$ROBODOJO_PHYSX_CACHE_AUDIT_DIR"
fi
export PYTHONPATH="$adapter"${MATRIX_TRITON_OVERLAY:+:"$MATRIX_TRITON_OVERLAY"}:"$MATRIX_RUNTIME_ROOT":"$MATRIX_RLINF_ROOT"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/rds-sft80000-$$}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/rds-sft80000-triton}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export NCCL_MIN_NCHANNELS=1 NCCL_ALGO=Ring NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo NCCL_CUMEM_ENABLE=0
unset RAY_ADDRESS CUDA_LAUNCH_BLOCKING ROBODOJO_CANDIDATE_CAMERA_DIAGNOSTICS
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
  bash "$adapter/idle_check.sh"
fi
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 5 > "$MATRIX_OUTPUT/gpu-samples.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
export PYTHONFAULTHANDLER=1
driver_exit=0
"$MATRIX_PYTHON" -X faulthandler "$adapter/sft80000_driver.py" || driver_exit=$?
audit_exit=0
"$MATRIX_PYTHON" "$adapter/collect_driver_exit.py" "$MATRIX_OUTPUT" "$RAY_TMPDIR" "$driver_exit" || audit_exit=$?
if (( driver_exit != 0 )); then
  exit "$driver_exit"
fi
exit "$audit_exit"
