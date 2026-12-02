#!/usr/bin/env bash
set -uo pipefail
: "${W1_OUTPUT:?}" "${W1_GPU:?}"
export TZ=CST-8 OMNI_KIT_ACCEPT_EULA=YES NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json ROBODOJO_PROBE_SINGLE_GPU=1 ROBODOJO_PROBE_AUTO_RENDER=1
base=/dexmal-jingxinghui-data/dexmalsim/analysis/robodojo-shared-world-20261201
snapshot=/dexmal-jingxinghui-data/operations/robodojo-shared-world-20261201/boss/w1l16-candidate-replay-20261202/source-runtime
export ROBODOJO_SOURCE_ROOT="$snapshot/robodojo_runtime/_source"
export ROBODOJO_ASSETS_ROOT=/dexmal-jingxinghui-data/operations/robodojo-shared-world-20261201/assets
export ABLATION_ENV=robodojo ABLATION_COT=on
export W1_TRACE_OUTPUT="$W1_OUTPUT" W1_SOURCE_CONFIG=/dexmal-jingxinghui-data/operations/robodojo-shared-world-20261201/boss/v18-resident-matrix/w1-l16/rep-00/resolved-config.yaml
export CUDA_VISIBLE_DEVICES="$W1_GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here":/tmp/robodojo-triton-recovery-20261202/overlay:"$snapshot":"$base/rlinf-pr1930":"$base/dexbotic-open":"$base/rlinf/examples/embodiment/dm05_rl50/runtime"
mkdir -p "$W1_OUTPUT"
if ! timeout 10s nvidia-smi --query-gpu=index,pci.bus_id,uuid,name,driver_version,memory.total --format=csv > "$W1_OUTPUT/gpu-identity.csv"; then echo 'GPU identity unavailable' >&2; exit 2; fi
if ! timeout 10s nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader > "$W1_OUTPUT/gpu-before.csv"; then echo 'GPU processes unavailable' >&2; exit 2; fi
if [ -s "$W1_OUTPUT/gpu-before.csv" ]; then echo 'GPU compute processes present; refuse' >&2; exit 2; fi
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu --format=csv -l 5 > "$W1_OUTPUT/gpu-samples.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
timeout --signal=TERM --kill-after=20s 3700s /tmp/robodojo-rlinf-recovery-20261202/bin/python "$here/probe.py"
status=$?
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
trap - EXIT
if ! timeout 10s nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader > "$W1_OUTPUT/gpu-after.csv"; then echo 'GPU cleanup status unknown' >&2; exit 4; fi
if [ -s "$W1_OUTPUT/gpu-after.csv" ]; then echo 'GPU processes remain; no further diagnostic will start' >&2; exit 4; fi
exit "$status"
