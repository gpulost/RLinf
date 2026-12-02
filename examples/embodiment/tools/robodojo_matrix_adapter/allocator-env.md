# Optional allocator environment

Set `SFT80000_MALLOC_ARENA_MAX=2` before invoking `sft80000_run.sh` to opt in.
The launcher validates the value and exports `MALLOC_ARENA_MAX` and
`ROBODOJO_EXPECT_MALLOC_ARENA_MAX` before starting the Python/Ray driver. It
fails on a conflicting pre-existing value and requires a RoboDojo runtime
containing `arena_exec_audit.py`. With no option, existing behavior is unchanged.

RLinf propagates the launch environment through its cluster node environment
and Ray worker runtime environment. Each new shared World and candidate then
checks its original Linux exec environment before Kit starts. Preserve the
`allocator-env.txt` and World/candidate `allocator exec verified` log records
as provenance. An exec environment check establishes inheritance, not which
allocator handled every native allocation. Existing Ray clusters and multi-node
setups need separate validation; set the value before starting Ray on each node
when possible.

This is a memory experiment, not an inference or physics optimization. It must
not be enabled for a production run until the actual workload's camera,
closed-loop policy quality, memory and throughput have been validated.
