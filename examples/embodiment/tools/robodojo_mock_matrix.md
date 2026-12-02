# RoboDojo resident-policy mock matrix controller

This controller plans and summarizes eight-GPU tests. Run the included
`robodojo_matrix_adapter/run.sh` inside the designated job after checking GPU
availability. The adapter verifies the live World layout, policy residency and
per-rank GPU assignments.

`python robodojo_mock_matrix.py plan` prints the nine cases. W is the number
of live World instances per GPU. L is the number of lanes per World.
Every case uses one rollout inference stage per GPU, with `W * L` local
environments and `8 * W * L` in total. Each stage collects 48 chunks.
Report actual executed steps, truncations and rollout wall time for each case.

The ordinary mock keeps the real policy resident and returns zero actions.
For a fixed-observation comparison, run `PAIR_ARM=mock`, `real` and optionally
`graph` in separate output roots with the same `PAIR_SEEDS_PATH`. All arms
send zero actions to the simulator. The real and Graph arms also execute the
policy and record hashes of its inputs. The Graph arm loads its model from
`GRAPH_DEXBOTIC_ROOT` and checks actual replay counters on each rollout rank.

For a W1 policy using the interleaved left-arm, left-gripper, right-arm,
right-gripper layout with the RoboDojo native layout, set
`MATRIX_STATE_ACTION_ORDER=aloha` for the adapter. This selects the existing
bidirectional state and action permutation. An explicit
`MATRIX_W1_GRIPPER_WIDTH_M=0.08` additionally maps the simulator gripper's
unit interval to W1 widths in meters and maps policy widths back to the unit
interval. This linear endpoint mapping is a diagnostic assumption for the W1
checkpoint and has not been established as a general mapping between robots.

Each chunk record contains lane indices, episode indices, terminated/truncated
flags, current success and `episode.success_once`, return and episode length.
On auto-reset, these are taken from `final_info` before reset; a missing metric
is JSON null, not a failed episode. Set `MATRIX_REQUIRE_EPISODE_METRICS=1` to
fail on missing success_once, return or episode length for a completed episode.
Action hashes are captured at the policy-to-environment boundary, before the
environment's optional gripper conversion and action permutation.

The `run --output DIR [--repetitions N] [--case w1-l4 ...] ADAPTER [ARGS...]` command runs cases
serially. It sets `MATRIX_WORLDS`, `MATRIX_LANES`, `MATRIX_GPUS`,
`MATRIX_TOTAL_ENVS`, and a unique `MATRIX_OUTPUT`. The adapter must apply those
settings to an otherwise fixed workload, load one real checkpoint-backed policy
per GPU, keep it resident, replace only prediction, close all environments and
workers, and exit nonzero on errors. Keep the real runtime, image, checkpoint,
model settings, chunk length, scene and action policy fixed. A process lock
prevents a second instance with the *same* output root; it is not a GPU lock.
An operator or external scheduler must ensure GPU exclusivity and check for
leftover processes after a failed or interrupted run.

For each completed case the adapter writes:

* `result.json`: `rollout_seconds`, actual `executed_steps`, and `resets`.
* `resident.json`: `ranks`, an array of eight objects with distinct rank 0–7
  and `gpu_uuid`, positive `cuda_parameter_bytes`, zero
  `non_cuda_parameter_bytes`, and `verified_start`/`verified_end` true.
  These are adapter assertions, not an independent GPU attestation. Archive
  parameter and buffer device summaries, PID, GPU UUID, measured allocated and
  reserved memory, checkpoint identity, and source/config hashes separately.
  Investigate CPU buffers explicitly.

The controller stops at the first error or missing/invalid measurements and
never overwrites a run directory. After diagnosis and independently verifying
that the previous controller and all GPU workers have exited, use `run --resume`
with the same output root to skip validated cases and write a new numbered
attempt for an incomplete or failed case. The output lock prevents accidental
resume while the previous controller still holds its lock. `summary --output DIR` prints median wall
time and actual executed steps/s. Additional analysis should include latency
distribution, rank imbalance, reset counts, GPU peak memory, cold starts and
repetitions. Matching resident parameters does not match activations, kernel
contention, full Actor Channel collector/dispatcher or learning semantics.
