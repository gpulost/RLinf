# General pickup rollout

For the project layout, model and asset paths, and runnable R06/R07 setup, see
[RoboDojo General pickup 使用说明](README-RoboDojo.md).

The `SFT80000` inference-only RLinf launcher can use RoboDojo's native
`general_pickup` task when paired with a compatible shared-world runtime. Set
`SFT80000_TASK=general_pickup`, `SFT80000_LAYOUT_RNG_SEED` and
`SFT80000_POLICY_SEED` to explicit nonnegative integer seeds. Both configurations
use native absolute actions, the checkpoint's normalization and 0–1 grippers;
there is no PPO update. The runtime task defines success as lifting the target
by more than 10 cm, with an actual 200-step episode limit. The driver verifies
the task name and native limit reported by each world; do not replace that
predicate or assume every 50-action chunk executes all 50 steps.

`ROBODOJO_ASSETS_ROOT` must be a verified asset root with `discovery.json` and
`download-verification.json`. Preflight checks receipt/revision, every source
object path and size, and the numerically sorted layout inventory; it records
the inventory, SHA256 of each layout and base seeds in `workload.json`. Full
object hash verification is attested by the asset receipt, not repeated by
this preflight. Use the complete verified inventory for the benchmark. A
separate limited asset root may be used for smoke and must be labeled as such.

One stage per GPU and 2 worlds × 16 or 8 lanes are selected by
`SFT80000_LANES_PER_WORLD`; the default 48 decisions per lane match the Bottles
benchmark. `SFT80000_RESET_CONCURRENCY=1` limits simultaneous reset candidates
per GPU. Pin model, runtime, RLinf, wrapper, asset and workload identities as
with `SFT80000.md`; use `SFT80000_VELOCITY_GRAPH=0` for eager B4.

For an explicitly allocated GPU, a safety smoke can set `SFT80000_SMOKE=1`,
`SFT80000_SMOKE_GPU=0`, `SFT80000_SMOKE_LANES=4`, and
`SFT80000_SMOKE_DECISIONS=5`; this is one world and at most five decisions, not
a full epoch. A full-inventory single-GPU feasibility probe can instead use
`SFT80000_SMOKE_WORLDS=2`, `SFT80000_SMOKE_LANES=16` and the verified full
asset root; its results are not a multi-GPU throughput result. Both probes use
the same external policy and real runtime. Verify local
GPU idleness and ownership before running. No Job is submitted by the launcher.

A seeded layout RNG derives each lane's sequence from its global lane ID,
independent of which World holds it. Policy randomness is seeded by rollout
rank. Successful reset layout ID and simulator seed are logged per lane,
including terminal pre-reset state. A shared seed and inventory do not prove
identical episodes across runs: different terminations, failed candidate
retries, hardware or inference batching can alter RNG consumption or physics.
Retain the actual layout and simulator seed trace and qualify any pairing claim.

The controller logs action hashes and executed prefixes, not reconstructable
training trajectories. Terminal rewards are chunk aggregates; this path does
not establish per-step PPO or GAE correctness. `maximum_action_slots` is only
an upper bound: a successful episode may stop within the 50-action chunk.

For a large inventory, `SFT80000_STAGGER_INIT=1` initializes environment ranks
in order after the existing collective barrier and records actual cgroup-v2
`memory.current`, `memory.max`, `memory.stat`, and `memory.events` to
`cgroup-admission.jsonl`. It stops and cleans up owned workers if actual cgroup
usage reaches `SFT80000_CGROUP_MAX_RATIO` (default 0.95); it does not reject
based on projected RSS. Each rank has a finite initialization deadline, default
3600 seconds (`SFT80000_RANK_INIT_TIMEOUT_S`). A rank waiting for its grant
has a separate budget of eight times the rank deadline plus 300 seconds, so
later ranks are not timed out while earlier ranks initialize. It also checks memory during
rollout. Initialization time includes serial rank setup; rollout timing starts
after all environments are ready. Use the same guard for both comparisons.

Set `SFT80000_PARALLEL_INIT=1` to load the policy first and grant all eight
environment ranks permission to initialize together. This flag takes precedence
over `SFT80000_STAGGER_INIT`. The same cgroup threshold applies during model
loading, environment startup, and rollout. The timeout bounds model loading
and parallel environment startup separately. Each rank records its worker PID,
UTC+8 time and monotonic timestamp in `init-gates/started-<rank>` at environment
construction and `ready-<rank>` after cold reset. `init-gates/progress.json`
lists ranks by milestone. The independent per-GPU reset limit still comes
from `SFT80000_RESET_CONCURRENCY`.

The independent World coordinator accepts `--world-init-mode staggered_world`
(the default) or `--world-init-mode parallel_rank`. In `staggered_world`, the
16 Worlds have deadlines 7.5 seconds apart in the order GPU rank 0–7, then the
second World on each GPU. In `parallel_rank`, all GPU ranks may start together;
the second World on a GPU starts after that GPU's first World completes its
initial reset and camera capture. A ready World begins independent rollout
without waiting for another GPU or World. `schedule.json` records the mode,
the planned launch deadlines and the per-GPU readiness dependency. The actual
launch and ready times remain in the World logs. For example:

```bash
python examples/embodiment/tools/robodojo_matrix_adapter/r07_coordinator.py \
  --config /path/to/config.yaml --output /path/to/output \
  --world-init-mode parallel_rank
```

The mode controls initialization only. The independent World coordinator uses
the RLinf policy adapter and retains independent World scheduling in both modes;
it does not switch to the synchronous RLinf EnvWorker used by R06. The
`parallel_rank` per-GPU launch order approximates R06's serial startup of two
Worlds: R06 creates both remote workers before it resets or captures either,
whereas this runner starts its second World after the first is fully ready.
