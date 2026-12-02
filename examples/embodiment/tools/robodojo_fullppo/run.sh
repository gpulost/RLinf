#!/usr/bin/env bash
# One bounded real v18-style rollout plus PPO iteration; caller must reserve node.
set -euo pipefail
: "${FULLPPO_ROOT:?}" "${FULLPPO_OUTPUT:?}" "${FULLPPO_MONITOR:?}"
for dir in source-rlinf source-robodojo source-dexbotic source-historical; do test -d "$FULLPPO_ROOT/$dir"; done
export TZ=CST-8 OMNI_KIT_ACCEPT_EULA=YES NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json ROBODOJO_PROBE_SINGLE_GPU=1 ROBODOJO_PROBE_AUTO_RENDER=1
export ROBODOJO_SOURCE_ROOT="$FULLPPO_ROOT/source-robodojo/robodojo_runtime/_source"
export ROBODOJO_ASSETS_ROOT=/dexmal-jingxinghui-data/operations/robodojo-shared-world-20261201/assets
export RLINF_ROOT="$FULLPPO_ROOT/source-rlinf" RLINF_EXT_MODULE=singleworld_ppo_ext ABLATION_ENV=robodojo ABLATION_COT=on
historical="$FULLPPO_ROOT/source-historical/examples/embodiment/dm05_rl50/runtime"
export PYTHONPATH="/tmp/robodojo-triton-recovery-20261202/overlay:$RLINF_ROOT/examples/embodiment/tools/robodojo_fullppo:$FULLPPO_ROOT/source-robodojo:$RLINF_ROOT:$FULLPPO_ROOT/source-dexbotic:$historical"
export TRITON_CACHE_DIR=/tmp/robodojo-fullppo-oneworld-triton RAY_TMPDIR=/tmp/rds-fullppo-oneworld-20261202
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export NCCL_MIN_NCHANNELS=1 NCCL_ALGO=Ring NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo NCCL_CUMEM_ENABLE=0 CUDA_LAUNCH_BLOCKING=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,NET ROBODOJO_NCCL_SHM_DISABLE=1
unset CUDA_VISIBLE_DEVICES RAY_ADDRESS NCCL_HOSTID ROBODOJO_CANDIDATE_CAMERA_DIAGNOSTICS
py=/tmp/robodojo-rlinf-recovery-20261202/bin/python
"$py" -c 'import triton; assert triton.__version__ == "3.5.1" and triton.__file__.startswith("/tmp/robodojo-triton-recovery-20261202/overlay/")'
mkdir -p "$RAY_TMPDIR"
"$py" "$FULLPPO_MONITOR" "$FULLPPO_OUTPUT/gpu.jsonl" > "$FULLPPO_OUTPUT/monitor.log" 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
set +e
timeout --kill-after=60s 14400s "$py" "$historical/train.py" --config-path "$FULLPPO_OUTPUT" --config-name config > "$FULLPPO_OUTPUT/train.log" 2>&1
status=$?
set -e
printf '%s\n' "$status" > "$FULLPPO_OUTPUT/train.exit"
exit "$status"
