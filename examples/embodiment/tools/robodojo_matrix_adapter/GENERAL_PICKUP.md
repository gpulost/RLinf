# General pickup rollout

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


## Multi-node W2L16 deployment

The experimental `SFT80000_MULTINODE=1` path uses a dedicated, already-started
Ray cluster. Set `SFT80000_NODE_COUNT=8` for eight nodes with one GPU each,
or leave it at the default of two nodes with four GPUs each. The Ray processes
on every node need the same model, source, output and allocator
environment before startup. Set `RLINF_NODE_RANK` separately on each node,
`RAY_ADDRESS` to the head's explicit IPv4 address and port, and
`RLINF_COMM_NET_DEVICES` to the non-loopback interface on each replica. The launcher reads the per-node JSON paths from `SFT80000_NODE0_REPORT` through
`SFT80000_NODE{N-1}_REPORT`. Workers verify their actual GPU IDs and ranks.

Run with eager B4, `SFT80000_STAGGER_INIT=1`, the measured per-node guard
ratio, and a fresh private output path. Each World reports its actual settings
for eight camera reads, candidate state-only mode, disabled prestart and arena
limit 2. The driver checks physical GPU UUID and node-local PID bindings
before rollout and at completion. Trace filenames include the node rank because
PID namespaces in separate pods may overlap. A successful job includes matching
policy/environment action rows and 48 batches per rank, plus independent
provider, cgroup, GPU and process-cleanup receipts for every replica.

With eight single-GPU pods, set `SFT80000_EXPECTED_HOST_GIB` to the provider
capacity per physical machine and `SFT80000_HOST_MONITOR_DIR` to the frozen
host-memory probe. Up to four pods may share a machine. Each guard samples the
pod cgroup and the underlying host; physical pressure or MemAvailable below
96 GiB stops the job. Report the provider's physical host count separately
from the eight pod and Ray node identities.
