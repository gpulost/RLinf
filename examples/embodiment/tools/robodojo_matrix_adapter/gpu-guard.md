# Optional single-node GPU memory guard

Set `SFT80000_MAX_GPU_USED_RATIO` between 0.80 (inclusive) and 1 (exclusive)
for the inference-only general_pickup rollout with staggered initialization.
The driver queries NVML for all eight GPUs alongside each existing cgroup
sample and writes a private `gpu-admission.jsonl`. A missing or duplicate GPU,
invalid reading, or NVML failure fails closed. On pressure, it marks the owned
worker group's init gate as aborted and follows the driver's scoped Ray cleanup.
Without the variable, the guard is disabled.

A 0.94 setting on a 97,887 MiB device triggers at approximately 92,014 MiB.
Samples are about two seconds apart and can miss short-lived allocations; this
is not an OOM guarantee. Guard activation makes the rollout incomplete. Do not
signal or stop unrelated processes, and verify the task's actual cleanup before
another allocation.
