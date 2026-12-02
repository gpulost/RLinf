#!/usr/bin/env bash
set -uo pipefail
export TZ=CST-8 OMNI_KIT_ACCEPT_EULA=YES NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json ROBODOJO_PROBE_SINGLE_GPU=1 ROBODOJO_PROBE_AUTO_RENDER=1
export MATRIX_RUNTIME_ROOT="${MATRIX_RUNTIME_ROOT:?set MATRIX_RUNTIME_ROOT to the tested RoboDojo runtime checkout}"
export ROBODOJO_SOURCE_ROOT="$MATRIX_RUNTIME_ROOT/robodojo_runtime/_source"
export ROBODOJO_ASSETS_ROOT=/dexmal-jingxinghui-data/operations/robodojo-shared-world-20261201/assets
export REPO_PATH="${MATRIX_RLINF_ROOT:?set MATRIX_RLINF_ROOT to the tested RLinf checkout}"
export RLINF_ROOT="$REPO_PATH" RLINF_EXT_MODULE=mock_ext ABLATION_ENV=robodojo ABLATION_COT=on
export MOCK_OUTPUT="$MATRIX_OUTPUT"
for repo in "$REPO_PATH" "$MATRIX_RUNTIME_ROOT"; do
  test -d "$repo" || { echo "Missing source root: $repo" >&2; exit 2; }
  if ! commit=$(git -C "$repo" rev-parse --verify 'HEAD^{commit}'); then
    echo "Cannot verify git HEAD: $repo" >&2; exit 2
  fi
  if ! status=$(git -C "$repo" status --short); then
    echo "Cannot inspect git status: $repo" >&2; exit 2
  fi
  printf 'source=%s commit=%s\nstatus:\n%s\n' "$repo" "$commit" "$status" >> "$MOCK_OUTPUT/sources.txt"
done
export MOCK_ADAPTER_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${PAIR_ARM:-}" ]; then
  : "${PAIR_BASE_DEXBOTIC_ROOT:?set PAIR_BASE_DEXBOTIC_ROOT for paired source provenance}"
  : "${PAIR_ABLATION_ROOT:?set PAIR_ABLATION_ROOT for paired source provenance}"
else
  PAIR_BASE_DEXBOTIC_ROOT=/dexmal-jingxinghui-data/dexmalsim/analysis/robodojo-shared-world-20261201/dexbotic-open
  PAIR_ABLATION_ROOT=/dexmal-jingxinghui-data/dexmalsim/analysis/robodojo-shared-world-20261201/rlinf/examples/embodiment/dm05_rl50/runtime
fi
export PAIR_BASE_DEXBOTIC_ROOT PAIR_ABLATION_ROOT
export PYTHONPATH="$MOCK_ADAPTER_DIR":/tmp/robodojo-triton-recovery-20261202/overlay:"$MATRIX_RUNTIME_ROOT":"$REPO_PATH":"$PAIR_BASE_DEXBOTIC_ROOT":"$PAIR_ABLATION_ROOT"
export RAY_TMPDIR="/tmp/rds-matrix-${MATRIX_WORLDS}-${MATRIX_LANES}-$$" TRITON_CACHE_DIR=/tmp/rds-mock-v18-triton OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export NCCL_MIN_NCHANNELS=1 NCCL_ALGO=Ring NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo NCCL_CUMEM_ENABLE=0 CUDA_LAUNCH_BLOCKING=1
if [ "${CLOSED_LOOP_POLICY:-0}" = 1 ]; then
  unset CUDA_LAUNCH_BLOCKING
  printf 'CUDA_LAUNCH_BLOCKING=%s\n' "${CUDA_LAUNCH_BLOCKING-<unset>}" > "$MOCK_OUTPUT/cuda-launch-mode.txt"
fi
unset CUDA_VISIBLE_DEVICES RAY_ADDRESS ROBODOJO_CANDIDATE_CAMERA_DIAGNOSTICS
mkdir -p "$RAY_TMPDIR"
if ! bash "$MOCK_ADAPTER_DIR/idle_check.sh"; then
  echo 'GPU preflight did not verify idle state' >&2
  exit 3
fi
nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv -l 5 > "$MOCK_OUTPUT/gpu-samples.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
/tmp/robodojo-rlinf-recovery-20261202/bin/python "$MOCK_ADAPTER_DIR/driver.py"
status=$?
if [ "$status" -ne 0 ]; then exit "$status"; fi
if ! bash "$MOCK_ADAPTER_DIR/idle_check.sh"; then
  echo 'GPU cleanup did not verify idle state' >&2
  exit 4
fi
