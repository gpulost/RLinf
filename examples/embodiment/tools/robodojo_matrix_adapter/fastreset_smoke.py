# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check two randomly sampled same-task lanes through RLinf without a policy."""

import argparse
import json
import os
from pathlib import Path

import ray
import torch
from hydra import compose, initialize_config_dir

from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv


def run(task: str, owner: str, output: Path) -> dict:
    config_dir = Path(__file__).resolve().parents[2] / "config"
    os.environ["ROBODOJO_WORLD_TOPOLOGY_AUDIT"] = "1"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(
            config_name="robodojo_put_bottles_into_dustbin_ppo_openpi_pi05",
            overrides=[
                "+env@env.train=robodojo_shared_world_fastreset",
                "+env@env.eval=robodojo_shared_world_fastreset",
                f"+robodojo_task={task}",
                f"runner.logger.log_path={output}",
                "env.train.max_episode_steps=3",
            ],
        )
    if owner == "ray":
        ray.init(
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            runtime_env={"env_vars": {"ROBODOJO_WORLD_TOPOLOGY_AUDIT": "1"}},
        )
    env = None
    try:
        env = RoboDojoEnv(cfg.env.train, 2, 0, 1, object() if owner == "ray" else None)
        obs, _ = env.reset()
        (world,) = env.world_topology()
        assert world["task_name"] == task and world["lanes"] == 2
        assert (
            world["reset_mode"] == "reset_dr_fast" and world["candidate_processes"] == 0
        )
        assert world["eval_seed"] == cfg.env.train.task_config.eval_seed
        assert obs["main_images"].shape[0] == 2 and obs["wrist_images"].shape[:2] == (
            2,
            2,
        )
        assert obs["states"].shape == (2, 14) and torch.isfinite(obs["states"]).all()
        initial = list(obs["session_ids"])
        # Offset the lane episode lengths to force a partial autoreset inside chunk_step.
        obs, reward, term, trunc, first = env.step(obs["states"], auto_reset=False)
        assert not (term | trunc).any() and first["executed_steps"] == [1, 1]
        assert torch.equal(reward, torch.zeros_like(reward))
        obs, _ = env.reset(env_idx=[0])
        (partial,) = env.world_topology()
        assert (
            obs["session_ids"][0] != initial[0] and obs["session_ids"][1] == initial[1]
        )
        assert partial["lane_episodes"][1] == world["lane_episodes"][1]
        sessions = list(obs["session_ids"])
        chunk = obs["states"][:, None, :].expand(-1, 2, -1).clone()
        obs_list, rewards, terms, truncs, info_list = env.chunk_step(chunk)
        info = info_list[-1]
        assert not terms.any() and truncs.tolist() == [[False, False], [False, True]]
        assert (
            not rewards.any()
            and not torch.as_tensor(info["final_info"]["success"]).any()
        )
        assert info["valid_action_mask"].all() and info["_final_info"].tolist() == [
            False,
            True,
        ]
        assert info["final_observation"]["session_ids"] == sessions
        current = obs_list[-1]
        assert (
            current["session_ids"][0] == sessions[0]
            and current["session_ids"][1] != sessions[1]
        )
        assert current["current_action_steps"].tolist() == [2, 0]
        (resumed,) = env.world_topology()
        assert (
            resumed["pid"] == world["pid"]
            and resumed["lane_episodes"][0] == partial["lane_episodes"][0]
        )
        for topology, selected in ((partial, 0), (resumed, 1)):
            audit = topology["last_reset_audit"]
            assert audit["selected"] == [selected] and audit["peer_lanes"] == [
                1 - selected
            ]
            assert (
                audit["peers_unchanged"]
                and audit["restored_verified"]
                and audit["verified_fields"]
            )
            assert audit["global_rng_before"] == audit["global_rng_after"]
        return {
            "task": task,
            "owner": owner,
            "success": True,
            "lane_episodes": [x["lane_episodes"] for x in (world, partial, resumed)],
            "chunk_rewards": rewards.tolist(),
            "chunk_terminations": terms.tolist(),
            "chunk_truncations": truncs.tolist(),
            "executed_mask": info["valid_action_mask"].tolist(),
            "final_observation_steps": info["final_observation"][
                "current_action_steps"
            ].tolist(),
            "steps_after_auto_reset": current["current_action_steps"].tolist(),
            "audited_peer_resets": [0, 1],
        }
    finally:
        if env is not None:
            env.close(clear_cache=False)
        if owner == "ray":
            ray.shutdown()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This validation requires Python assertions to be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        required=True,
        help="Use a task that stays unfinished for three hold actions.",
    )
    parser.add_argument("--owner", choices=("local", "ray"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    receipt = run(args.task, args.owner, args.output.resolve())
    (args.output / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
