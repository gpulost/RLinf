# Shared World fast reset in RLinf

This Hydra overlay runs two ARX-X5 lanes per World. Both lanes use the task selected by the caller. Each lane draws its own saved layout and simulation seed from the specified eval seed directory. The runtime must support `reset_dr_fast`; the measured version is RoboDojo `44d565ced6c4c8f88a39a1295e8b68d1237619dc`.

From the RLinf checkout, set `ROBODOJO_ASSETS_ROOT` to the authorized directory containing `Assets/`, and set `ROBODOJO_ISAAC_MDL_CACHE` to the verified material cache if required by the task. Use paths that resolve in the simulator worker. With an installed model and its matching normalization statistics, the normal launcher accepts the overlay for both train and eval.

```bash
bash examples/embodiment/run_embodiment.sh robodojo_put_bottles_into_dustbin_ppo_openpi_pi05 ALOHA \
  +env@env.train=robodojo_shared_world_fastreset \
  +env@env.eval=robodojo_shared_world_fastreset \
  +robodojo_task=insert_key \
  actor.model.model_path="$POLICY_CHECKPOINT"
```

Set `env.train.task_config.layout_rng_seed` and `env.eval.task_config.layout_rng_seed` separately if those streams should differ. Each defaults to its environment's `seed`. Choose a topology with a multiple of two lanes per stage. The inherited `use_custom_reward=true` pays the configured relative success reward. To return native task rewards, set `env.train.use_custom_reward=false` or its eval counterpart.

For fixed eval replay, also pass `env.eval.task_config.random=false` and `env.eval.seeds_path=/absolute/path/to/seeds.json`. A minimal manifest for this example is `{"insert_key":{"success_seeds":[0,1]}}`. Indices refer to positions in that task's numerically sorted saved-layout inventory for the selected `env.eval.task_config.eval_seed`. Check them against the installed corpus. The original bottles benchmark's bundled manifest lists only `put_bottles_into_dustbin`. A task name ending in `_random` identifies a task configuration and can still be used with fixed replay.

## GPU smoke without a checkpoint

Set `REPO_PATH` to the checkout, `EMBODIED_PATH="$REPO_PATH/examples/embodiment"`, and make the checked-out RLinf and runtime importable in the Isaac 5.1 Python environment. Run each owner on the same task with a fresh output directory.

```bash
for owner in local ray; do
  python examples/embodiment/tools/robodojo_matrix_adapter/fastreset_smoke.py \
    --owner "$owner" --task insert_key --output "$PRIVATE_OUTPUT/$owner"
done
```

The probe sends hold actions. It sets a three-step episode limit, resets one lane, and submits a two-action chunk. It checks both sessions, both peer-reset audits, reward and done tensors, final observations, executed masks, and selective autoreset at truncation. It requires the sampled task to stay unfinished through those hold actions. The output records actual sampled layout indices and simulation seeds. This probe measures adapter behavior over a short episode. Policy success and completed PPO updates require a separate workload.
