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

"""Adapt a RoboDojo runtime bridge to RLinf's vector environment contract.

The optional rlinf-robodojo-runtime>=0.3.0 distribution exports
robodojo_runtime.bridge.VectorEnv:
* VectorEnv(task_config: dict, n_envs: int, env_seeds: list[int]) owns simulator
  resources. ROBODOJO_ASSETS_ROOT is set from cfg.assets_path when provided;
  it names the directory containing Assets/, not Assets/ itself.
  A runtime that supports task_config.shared_world=true advertises
  VectorEnv.supports_shared_world = True. Group-capable runtimes can divide a
  single stage batch into worlds of task_config.shared_world_lanes_per_world.
* reset(env_idx=None, env_seeds=...) resets all or selected slots. Seeds always
  contain n_envs entries, indexed by global slot, even for a partial reset.
* get_obs() returns n_envs dictionaries with full_image (H, W, 3 uint8),
  optional left_wrist_image/right_wrist_image of the same shape, state (D
  float32), and instruction (str). Camera availability must match across slots.
* step(actions) accepts a NumPy array (N, H, A) and returns
  (obs, rewards, terminations, truncations, infos). Obs has the get_obs format;
  rewards and boolean flags have shape (N,), and infos is N dictionaries with
  matching keys (optional success: bool). Rewards are totals over the chunk.
  The bridge must not auto-reset. Terminal slots stay latched until reset.
  Shared World bridges report each lane's actual executed_steps in infos.
* check_seeds(seeds) returns one validity boolean per input seed.
* close(clear_cache: bool) releases simulator resources.

The runtime converts vision.cam_head/cam_left_wrist/cam_right_wrist and state.*
to the observation schema above, and maps policy vectors to RoboDojo's
left_arm_joint_state, right_arm_joint_state, left_ee_joint_state and
right_ee_joint_state action keys. Joint ordering and widths belong to task_config;
the wrapper does not assume a particular robot or import simulator code.

step returns batched observations and (N,) tensors. chunk_step returns one final
observation/info entry and (N, H) tensors: aggregate reward and terminal flags
occupy the last column. elapsed_steps counts submitted control steps, including
the padded remainder after early termination; simulator step limits are conveyed
through truncations. RLinf also enforces cfg.max_episode_steps.
Keep enable_offload false: this adapter exposes terminal offload, not suspend/resume.
"""

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import gymnasium as gym
import numpy as np
import ray
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from rlinf.envs.utils import (
    center_crop_image,
    list_of_dict_to_dict_of_list,
    partition_success_seeds,
    valid_action_mask_from_counts,
)

__all__ = ["RoboDojoEnv"]

_NATIVE_ACTION_LABELS = ("left_arm", "right_arm", "left_gripper", "right_gripper")
_ALOHA_ACTION_LABELS = ("left_arm", "left_gripper", "right_arm", "right_gripper")

# Saved layouts occasionally fail RoboDojo's settle check: an object drifts past
# its 4 cm / 5 degree threshold, differently on each replay of the same layout.
# The official evaluator abandons such a layout and continues; here the reset is
# retried instead, otherwise UnStableError reaches the worker and ends the run.
UNSTABLE_RESET_ATTEMPTS = 8


_TERMINAL_RESET_ERRORS = frozenset(
    {"_CandidateCleanupError", "RandomSceneUnstableExhausted"}
)
_RETRYABLE_RESET_ERRORS = frozenset({"UnStableError", "_CandidateUnstable"})
_EXCEPTION_LINE = re.compile(r"^(?:[\w]+\.)*(?P<name>[A-Za-z_]\w*)(?::(?: .*)?)?$")


def _is_unstable_scene(exc: BaseException) -> bool:
    """Accept only a typed settle failure or its serialized Ray traceback."""
    # A grouped World may report a candidate instability after another World
    # has committed its reset. Never retry a vector whose owner reports it is
    # invalid. Older runtimes without metadata retain their existing behavior.
    candidates = [exc]
    if isinstance(exc, ray.exceptions.RayTaskError):
        candidates.append(exc.cause)
    for candidate in candidates:
        metadata = getattr(candidate, "robodojo_failure", None)
        if metadata is not None and (
            not isinstance(metadata, dict) or metadata.get("state_invalid") is not False
        ):
            return False
    if not isinstance(exc, ray.exceptions.RayTaskError):
        return type(exc).__name__ == "UnStableError" and not (
            exc.__cause__ or exc.__context__
        )

    cause = exc.cause
    if type(cause).__name__ == "UnStableError":
        return not (cause.__cause__ or cause.__context__)
    if type(cause) is not RuntimeError or cause.__cause__ or cause.__context__:
        return False
    detail = str(cause)
    if not detail.startswith("Traceback (most recent call last):\n"):
        return False
    lines = [line.strip() for line in detail.splitlines() if line.strip()]
    matches = [_EXCEPTION_LINE.fullmatch(line) for line in lines]
    if any(
        match and match.group("name") in _TERMINAL_RESET_ERRORS for match in matches
    ):
        return False
    last = matches[-1]
    return bool(last and last.group("name") in _RETRYABLE_RESET_ERRORS)


def _runtime_asset_root():
    """Use the installed runtime's fallback when no asset path was configured."""
    import robodojo_runtime

    root = os.environ.get("ROBODOJO_ASSETS_ROOT")
    if root:
        return root
    resolve = getattr(robodojo_runtime, "assets_root", None)
    return resolve() if resolve is not None else os.environ.get("ROBODOJO_SOURCE_ROOT")


def _read_asset_manifest(path: Path) -> dict | None:
    def unique_items(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate key {key!r} in {path}")
            result[key] = value
        return result

    try:
        with path.open() as stream:
            value = json.load(stream, object_pairs_hook=unique_items)
    except FileNotFoundError:
        if path.is_symlink():
            raise ValueError(f"Broken managed asset manifest link: {path}") from None
        return None
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in managed asset manifest {path}")
    return value


def _validate_managed_asset_profiles(assets_root, task_config):
    """Require explicit mass profiles for both formats of staged collider trees."""
    if not assets_root:
        return
    root = Path(assets_root)
    provenance = _read_asset_manifest(root / "derived-provenance.json")
    config = _read_asset_manifest(root / "asset-config.json")
    if provenance is None:
        # Some official roots also carry standalone material options.
        has_profiles = config and (
            str(config.get("schema", "")).startswith("robodojo.asset-profiles.")
            or any(isinstance(row, dict) and row.get("rigid_mass_profiles") for row in config.values())
        )
        if not has_profiles:
            return
    if not provenance or not config:
        raise ValueError(f"Incomplete managed asset tree at {root}: expected provenance and asset config")
    if "schema" in config:
        if config["schema"] != "robodojo.asset-profiles.v1" or set(config) != {"schema", "rigid_mass_profiles"}:
            raise ValueError(f"Unknown managed asset schema in {root}")
        expected = config.get("rigid_mass_profiles")
        if any(
            not isinstance(row, dict) or not isinstance(row.get("authorization"), dict)
            or row["authorization"].get("mass_receipt_sha256") != row.get("mass_receipt_sha256")
            for row in provenance.values()
        ):
            raise ValueError(f"Missing asset authorization in {root}/derived-provenance.json")
    else:
        task = task_config.get("task_name")
        entry = config.get(task)
        if not isinstance(entry, dict):
            raise ValueError(f"Managed asset tree {root} has no configuration for task {task!r}")
        if any(not isinstance(row, dict) or "authorization" in row for row in provenance.values()):
            raise ValueError(f"Managed asset provenance and legacy config disagree in {root}")
        expected = entry.get("rigid_mass_profiles")
    if not isinstance(expected, dict) or expected.keys() != provenance.keys():
        raise ValueError(f"Managed asset profiles disagree with provenance in {root}")
    if task_config.get("rigid_mass_profiles") != expected:
        raise ValueError(
            f"Managed asset tree {root} requires task_config.rigid_mass_profiles "
            "to match asset-config.json. Supply its explicit source and receipt paths."
        )
    for logical, pair in expected.items():
        if (not isinstance(pair, dict) or set(pair) != {"receipt", "source"}
                or any(not isinstance(path, str) or not Path(path).is_absolute() for path in pair.values())):
            raise ValueError(f"Invalid managed asset profile for {logical} in {root}")
        receipt = Path(pair["receipt"])
        actual = hashlib.sha256(receipt.read_bytes()).hexdigest()
        if actual != provenance[logical].get("mass_receipt_sha256"):
            raise ValueError(f"Managed mass receipt differs from provenance for {logical} in {root}")


def _curobo_config_resolves(config: Path) -> bool:
    """Whether a curobo config's asset root and URDF exist on this machine."""
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def _create_curobo_configs(assets_path: str) -> None:
    """Make each robot's ``curobo.yml`` readable by the runtime.

    The dataset publishes ``curobo_tmp.yml`` templates whose ``${ASSETS_PATH}``
    placeholder the runtime does not expand, while the runtime opens
    ``curobo.yml`` directly. Render a missing file, and rerender one whose paths
    do not resolve (for example after moving the asset tree); keep a usable file
    because it may carry local edits.
    """
    for robot in sorted((Path(assets_path) / "Assets" / "Robots").iterdir()):
        if not robot.is_dir():
            continue
        config = robot / "curobo.yml"
        if config.is_file() and _curobo_config_resolves(config):
            continue
        template = robot / "curobo_tmp.yml"
        if not template.is_file():
            raise FileNotFoundError(
                f"{robot} has no usable curobo.yml and no curobo_tmp.yml "
                "template; the RoboDojo runtime cannot build its motion planner."
            )
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(f".{config.name}.{os.getpid()}.tmp")
        temporary.write_text(content)
        if config.exists():
            os.replace(temporary, config)
        else:
            try:
                os.link(temporary, config)
            except FileExistsError:
                pass
            finally:
                temporary.unlink()


@ray.remote(
    num_cpus=1, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboDojoProcess:
    """Own a RoboDojo bridge on a synchronous Ray actor's main thread.

    In-process Isaac applications must be created and torn down on the main
    thread. Each stage has its own actor because EnvWorker is async.
    """

    def __init__(self, task_config: dict, n_envs: int, env_seeds: list[int]):
        from robodojo_runtime.bridge import VectorEnv

        _validate_managed_asset_profiles(_runtime_asset_root(), task_config)
        if (
            task_config.get("shared_world", False)
            and getattr(VectorEnv, "supports_shared_world", False) is not True
        ):
            raise RuntimeError(
                "task_config.shared_world=true requires a RoboDojo runtime with "
                "VectorEnv.supports_shared_world=True. Install a compatible runtime "
                "in the env worker's Python environment or set shared_world=false."
            )
        if (
            "shared_world_lanes_per_world" in task_config
            and getattr(VectorEnv, "supports_shared_world_groups", False) is not True
        ):
            raise RuntimeError(
                "shared_world_lanes_per_world requires a RoboDojo runtime "
                "with VectorEnv.supports_shared_world_groups=True"
            )
        self.venv = VectorEnv(
            task_config=task_config, n_envs=n_envs, env_seeds=env_seeds
        )

    def ready(self) -> None:
        """Confirm construction without touching the scene."""

    def world_topology(self) -> list[dict]:
        """Query each live Isaac process for the number of lanes in its scene."""
        return self.venv.world_topology()

    def reset(self, env_idx: Any = None, env_seeds: list[int] | None = None) -> None:
        self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)

    def get_obs(self) -> list[dict]:
        return self.venv.get_obs()

    def step(self, actions: np.ndarray) -> tuple:
        return self.venv.step(actions)

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        return self.venv.check_seeds(seeds)

    def close(self, clear_cache: bool = True) -> None:
        self.venv.close(clear_cache)


class _RemoteVectorEnv:
    """Own a ``RoboDojoProcess`` actor and expose it through the ``VectorEnv`` API.

    ``RoboDojoEnv`` then drives one bridge type whether the runtime lives in
    this process or in the actor.
    """

    def __init__(
        self,
        task_config: dict,
        n_envs: int,
        env_seeds: list[int],
        env_vars: dict[str, str],
    ) -> None:
        process = RoboDojoProcess.options(
            name=f"RoboDojoProcess-{uuid4().hex}",
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(), soft=False
            ),
            runtime_env={"env_vars": env_vars},
        ).remote(task_config, n_envs, env_seeds)
        try:
            ray.get(process.ready.remote())
        except BaseException:
            # The bridge may have partially created simulator resources.
            self._kill(process)
            raise
        self._process: Any = process

    @staticmethod
    def _kill(process: Any) -> None:
        if ray.is_initialized():
            try:
                ray.kill(process, no_restart=True)
            except ray.exceptions.RayActorError:
                pass

    def world_topology(self) -> list[dict]:
        """Query the simulator's live World topology."""
        return ray.get(self._process.world_topology.remote())

    def reset(self, env_idx: Any = None, env_seeds: list[int] | None = None) -> None:
        ray.get(self._process.reset.remote(env_idx=env_idx, env_seeds=env_seeds))

    def get_obs(self) -> list[dict]:
        return ray.get(self._process.get_obs.remote())

    def step(self, actions: np.ndarray) -> tuple:
        return ray.get(self._process.step.remote(actions))

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        return ray.get(self._process.check_seeds.remote(seeds))

    def close(self, clear_cache: bool = True) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if ray.is_initialized():
                try:
                    ray.get(process.close.remote(clear_cache))
                except ray.exceptions.RayActorError:
                    pass
        finally:
            self._kill(process)


def state_action_permutations(action_order: str, action_dims):
    """Return the index lists that convert between the runtime and model layouts.

    The runtime emits ``[left arm, right arm, left gripper, right gripper]``.
    OpenPI Aloha checkpoints (including RoboDojo's official Pi_05) are trained
    on ``[left arm, left gripper, right arm, right gripper]``. ``native`` keeps
    the runtime layout; ``aloha`` returns ``(env_to_model, model_to_env)``.
    """
    if action_order == "native":
        return None, None
    if action_order != "aloha":
        raise ValueError(
            f"state_action_order must be 'native' or 'aloha', got {action_order!r}."
        )
    if action_dims is None or len(action_dims) != 4:
        raise ValueError(
            "state_action_order='aloha' requires task_config.action_dims with "
            f"four widths, got {action_dims!r}."
        )
    widths = {
        label: int(width) for label, width in zip(_NATIVE_ACTION_LABELS, action_dims)
    }
    if any(width <= 0 for width in widths.values()):
        raise ValueError(f"action_dims must be positive, got {action_dims!r}.")

    starts = {}
    offset = 0
    for label in _NATIVE_ACTION_LABELS:
        starts[label] = offset
        offset += widths[label]

    native_to_model = [
        index
        for label in _ALOHA_ACTION_LABELS
        for index in range(starts[label], starts[label] + widths[label])
    ]
    model_to_native = [0] * len(native_to_model)
    for model_index, native_index in enumerate(native_to_model):
        model_to_native[native_index] = model_index
    return native_to_model, model_to_native


def task_config_for_instance(task_config, seed_offset: int, num_envs: int) -> dict:
    """Assign globally stable lane offsets only when an explicit RNG seed is set.

    EnvWorker's offset is rank * pipeline stages + stage. This assumes equal
    lane counts per stage, as in the one-stage fixed topology benchmark.
    """
    config = OmegaConf.to_container(task_config, resolve=True)
    if config.get("layout_rng_seed") is not None:
        seed = config["layout_rng_seed"]
        base_offset = config.get("layout_rng_lane_offset", 0)
        if type(seed) is not int or seed < 0 or type(base_offset) is not int or base_offset < 0:
            raise ValueError("layout RNG seed and base lane offset must be nonnegative integers")
        if seed_offset < 0 or num_envs <= 0:
            raise ValueError("seed offset and environment count are invalid")
        config["layout_rng_lane_offset"] = base_offset + seed_offset * num_envs
    return config


class RoboDojoEnv(gym.Env):
    """Own a runtime bridge and expose RoboTwin-style rollout operations.

    Args:
        cfg: RoboTwin-style settings, with RoboDojo-specific task_config.
        num_envs: Number of local vector slots, divisible by group_size.
        seed_offset: Worker seed offset.
        total_num_processes: Number of environment processes for seed partitioning.
        worker_info: Scheduler metadata for an ``EnvWorker`` (uses
            ``_RemoteVectorEnv``), or ``None`` to own ``VectorEnv`` directly
            on ``self.venv`` (requires the main thread when ``num_envs == 1``).
        record_metrics: Whether to include episode summaries in infos.
    """

    def __init__(
        self,
        cfg: DictConfig,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: Any,
        record_metrics: bool = True,
    ):
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = cfg.seed + seed_offset
        self.base_seed = cfg.seed
        self.seed_offset = seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.group_size = cfg.group_size
        if self.group_size <= 0 or num_envs <= 0 or num_envs % self.group_size:
            raise ValueError("num_envs must be positive and divisible by group_size.")
        self.num_group = num_envs // self.group_size
        self.auto_reset = cfg.auto_reset
        self.ignore_terminations = cfg.ignore_terminations
        self.use_rel_reward = cfg.use_rel_reward
        self.use_custom_reward = cfg.use_custom_reward
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.task_name = cfg.task_config.task_name
        shared_world = cfg.task_config.get("shared_world", False)
        if not isinstance(shared_world, bool):
            raise ValueError(
                f"task_config.shared_world must be a boolean, got {shared_world!r}."
            )
        self._session_ids = (
            [uuid4().hex for _ in range(num_envs)] if shared_world else None
        )
        self.center_crop = cfg.get("center_crop", False)
        self.state_action_order = str(cfg.get("state_action_order", "native")).lower()
        self._state_perm, self._action_perm = state_action_permutations(
            self.state_action_order, cfg.task_config.get("action_dims")
        )
        width = cfg.get("w1_gripper_width_m")
        self.w1_gripper_width_m = None if width is None else float(width)
        if self.w1_gripper_width_m is not None:
            if not math.isfinite(self.w1_gripper_width_m) or self.w1_gripper_width_m <= 0:
                raise ValueError("w1_gripper_width_m must be finite and positive")
            action_dims = cfg.task_config.get("action_dims")
            if (
                self.state_action_order != "aloha"
                or action_dims is None
                or list(action_dims) != [6, 6, 1, 1]
            ):
                raise ValueError(
                    "W1 gripper scaling requires aloha order and 6,6,1,1 action dimensions"
                )
        self.record_metrics = record_metrics
        self._is_start = True
        self.venv = None
        self._init_reset_state_ids()
        self._elapsed_steps = torch.zeros(num_envs, dtype=torch.long)
        self.prev_step_reward = torch.zeros(num_envs)
        self._done = torch.zeros(num_envs, dtype=torch.bool)
        if record_metrics:
            self._init_metrics()
        self._init_env()

    def _init_reset_state_ids(self) -> None:
        """Populate ``self.reset_state_ids`` from config or ``seeds_path``.

        Subclasses overriding this hook must set ``self.reset_state_ids``
        (and ``self._generator``, ``self.success_seeds``, and
        ``self._current_seed_index`` unless ``use_fixed_reset_state_ids`` is True).
        """
        self._generator = torch.Generator().manual_seed(self.seed)
        self.success_seeds = None
        self._current_seed_index = 0
        if self.cfg.get("seeds_path") is not None:
            with open(self.cfg.seeds_path) as stream:
                manifest = json.load(stream)
            try:
                task_seeds = manifest[self.task_name]
            except KeyError as exc:
                raise KeyError(
                    f"Task {self.task_name!r} is missing from seeds_path={self.cfg.seeds_path!r}. "
                    "Supply a manifest for this task, or explicitly use seeds_path=null "
                    "with task_config.random=true for random layouts."
                ) from exc
            seeds = task_seeds.get("success_seeds")
            if seeds is not None:
                self.success_seeds = partition_success_seeds(
                    torch.as_tensor(seeds, dtype=torch.long),
                    base_seed=self.base_seed,
                    seed_offset=self.seed_offset,
                    total_num_processes=self.total_num_processes,
                    num_group=self.num_group,
                )
                if not self.success_seeds.numel():
                    raise ValueError(
                        "Not enough success seeds for this worker's groups."
                    )
        if not self.cfg.task_config.get("random", False) and self.success_seeds is None:
            raise ValueError(
                "task_config.random=False replays saved layouts with ids 0..N-1, "
                f"so env.seeds_path must list them; got seeds_path={self.cfg.get('seeds_path')!r}."
            )
        self.update_reset_state_ids()

    def _init_env(self) -> None:
        assets_root = self.cfg.get("assets_path") or os.environ.get(
            "ROBODOJO_ASSETS_ROOT"
        )
        resolved_assets = (
            str(Path(assets_root).expanduser().resolve()) if assets_root else None
        )
        task_config = task_config_for_instance(
            self.cfg.task_config, self.seed_offset, self.num_envs
        )
        if resolved_assets is not None:
            _validate_managed_asset_profiles(resolved_assets, task_config)
            _create_curobo_configs(resolved_assets)
        env_seeds = self.reset_state_ids.tolist()
        if self.worker_info is None:
            os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            if resolved_assets is not None:
                os.environ["ROBODOJO_ASSETS_ROOT"] = resolved_assets
            from robodojo_runtime.bridge import VectorEnv

            if resolved_assets is None:
                _validate_managed_asset_profiles(_runtime_asset_root(), task_config)
            self.venv = VectorEnv(
                task_config=task_config,
                n_envs=self.num_envs,
                env_seeds=env_seeds,
            )
            return
        env_vars = {
            key: os.environ[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES",
                "OMNI_KIT_ACCEPT_EULA",
                "ISAAC_PATH",
                "EXP_PATH",
                "CARB_APP_PATH",
                "ROBODOJO_ISAAC_MDL_CACHE",
            )
            if key in os.environ
        }
        if resolved_assets is not None:
            env_vars["ROBODOJO_ASSETS_ROOT"] = resolved_assets
        env_vars.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        # RLinf assigns GPU visibility independently of Ray GPU resources.
        env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
        self.venv = _RemoteVectorEnv(task_config, self.num_envs, env_seeds, env_vars)

    @property
    def elapsed_steps(self) -> torch.Tensor:
        """Return submitted control-step counts for each slot."""
        return self._elapsed_steps

    @property
    def is_start(self) -> bool:
        """Whether this wrapper has not yet been reset."""
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start = value

    def _init_metrics(self) -> None:
        self.success_once = torch.zeros(self.num_envs, dtype=torch.bool)
        self.success_at_end = torch.zeros(self.num_envs, dtype=torch.bool)
        self.returns = torch.zeros(self.num_envs)

    def _reset_metrics(self, env_idx: Any = None) -> None:
        index = slice(None) if env_idx is None else env_idx
        self._elapsed_steps[index] = 0
        self.prev_step_reward[index] = 0
        self._done[index] = False
        if self.record_metrics:
            self.success_once[index] = False
            self.success_at_end[index] = False
            self.returns[index] = 0

    def _record_metrics(
        self,
        reward: torch.Tensor,
        infos: dict,
        active_mask: torch.Tensor | None = None,
    ) -> None:
        self.returns += reward
        episode = {
            "return": self.returns.clone(),
            "episode_len": self.elapsed_steps.clone(),
            "reward": self.returns / self.elapsed_steps.clamp_min(1),
        }
        if "success" in infos:
            infos["success"] = torch.as_tensor(
                infos["success"], dtype=torch.bool
            ).reshape(-1)
            success = (
                infos["success"]
                if active_mask is None
                else infos["success"] & active_mask
            )
            self.success_once |= success
            episode["success_once"] = self.success_once.clone()
            if self.ignore_terminations:
                if active_mask is None:
                    self.success_at_end = infos["success"].clone()
                else:
                    self.success_at_end = torch.where(
                        active_mask, infos["success"], self.success_at_end
                    )
                episode["success_at_end"] = self.success_at_end.clone()
        infos["episode"] = episode

    def _extract_obs_image(self, raw_obs: list[dict]) -> dict:
        def image_tensor(image: np.ndarray) -> torch.Tensor:
            image = Image.fromarray(np.asarray(image)).convert("RGB")
            if self.center_crop:
                image = center_crop_image(image)
            return torch.from_numpy(np.array(image))

        wrists = [
            [
                image_tensor(obs[key])
                for key in ("left_wrist_image", "right_wrist_image")
                if obs.get(key) is not None
            ]
            for obs in raw_obs
        ]
        states = torch.stack(
            [torch.as_tensor(obs["state"], dtype=torch.float32) for obs in raw_obs]
        )
        if self._state_perm is not None:
            states = states[..., self._state_perm]
        if self.w1_gripper_width_m is not None:
            states[..., [6, 13]] *= self.w1_gripper_width_m
        return {
            "main_images": torch.stack(
                [image_tensor(obs["full_image"]) for obs in raw_obs]
            ),
            "wrist_images": torch.stack([torch.stack(images) for images in wrists])
            if wrists[0]
            else None,
            "states": states,
            "task_descriptions": [obs["instruction"] for obs in raw_obs],
        }

    def _attach_session_observation(self, obs: dict) -> dict:
        if getattr(self, "_session_ids", None) is not None:
            # Copies keep terminal observations tied to the episode before reset.
            obs["session_ids"] = self._session_ids.copy()
            obs["current_action_steps"] = self._elapsed_steps.clone()
        return obs

    def reset(
        self, env_idx: int | list[int] | None = None, env_seeds: list[int] | None = None
    ) -> tuple[dict, dict]:
        """Reset selected slots and return all slots' observations and empty infos."""
        seeds = self.reset_state_ids.tolist() if env_seeds is None else list(env_seeds)
        for attempt in range(UNSTABLE_RESET_ATTEMPTS):
            try:
                self.venv.reset(env_idx=env_idx, env_seeds=seeds)
                break
            except Exception as exc:
                if (
                    not _is_unstable_scene(exc)
                    or attempt == UNSTABLE_RESET_ATTEMPTS - 1
                ):
                    raise
                # A saved layout failed the runtime's settle check. Draw the
                # next layout when this call owns the seeds; otherwise replay
                # the requested ones, since the check is not deterministic.
                if env_seeds is None:
                    self.update_reset_state_ids(env_idx)
                    seeds = self.reset_state_ids.tolist()
        observations = self._extract_obs_image(self.venv.get_obs())
        self._reset_metrics(env_idx)
        if self._session_ids is not None:
            indices = (
                range(self.num_envs) if env_idx is None else np.atleast_1d(env_idx)
            )
            for index in indices:
                self._session_ids[int(index)] = uuid4().hex
        self._attach_session_observation(observations)
        self._is_start = False
        return observations, {}

    def step(
        self,
        actions: torch.Tensor | np.ndarray | dict,
        auto_reset: bool = True,
        active_mask: torch.Tensor | None = None,
        reward_active_mask: torch.Tensor | None = None,
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Submit (N, A) or (N, H, A) actions and return aggregate chunk results."""
        if isinstance(actions, dict):
            actions = actions["actions"]
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions)
        if actions.ndim == 2:
            actions = actions[:, None, :]
        if (
            actions.ndim != 3
            or actions.shape[0] != self.num_envs
            or actions.shape[1] == 0
        ):
            raise ValueError(
                "Actions must have shape (num_envs, positive horizon, action_dim)."
            )
        if self.w1_gripper_width_m is not None:
            actions = actions.astype(np.result_type(actions.dtype, np.float32), copy=True)
            actions[..., [6, 13]] /= self.w1_gripper_width_m
        if self._action_perm is not None:
            actions = actions[..., self._action_perm]
        raw_obs, reward, terminated, truncated, info_list = self.venv.step(actions)
        obs = self._extract_obs_image(raw_obs)
        infos = list_of_dict_to_dict_of_list(info_list)
        active = (
            None
            if active_mask is None
            else active_mask.to(dtype=torch.bool).reshape(self.num_envs)
        )
        reward_active = (
            active
            if reward_active_mask is None
            else reward_active_mask.to(dtype=torch.bool).reshape(self.num_envs)
        )
        terminated = (
            torch.as_tensor(terminated, dtype=torch.bool).reshape(self.num_envs).clone()
        )
        truncated = (
            torch.as_tensor(truncated, dtype=torch.bool).reshape(self.num_envs).clone()
        )
        reward = torch.as_tensor(reward, dtype=torch.float32).reshape(self.num_envs)
        if self.use_custom_reward:
            current = self.cfg.reward_coef * terminated.float()
            reward = current - self.prev_step_reward if self.use_rel_reward else current
            if reward_active is not None:
                reward = torch.where(reward_active, reward, torch.zeros_like(reward))
            if active is not None:
                self.prev_step_reward = torch.where(
                    active, current, self.prev_step_reward
                )
            else:
                self.prev_step_reward = current
        elif reward_active is not None:
            reward = torch.where(reward_active, reward, torch.zeros_like(reward))
        if not self.ignore_terminations and "executed_steps" in infos:
            step_delta = torch.as_tensor(
                infos["executed_steps"], dtype=torch.long
            ).reshape(self.num_envs)
        else:
            step_delta = torch.full(
                (self.num_envs,), actions.shape[1], dtype=torch.long
            )
        if active is not None:
            self._elapsed_steps[active] += step_delta[active]
        else:
            self._elapsed_steps += step_delta
        if self.ignore_terminations:
            terminated.zero_()
        truncated = (
            truncated | (self.elapsed_steps >= self.cfg.max_episode_steps)
        ) & ~terminated
        if active is not None:
            terminated = terminated & active
            truncated = truncated & active
            if "executed_steps" in infos:
                executed = torch.as_tensor(infos["executed_steps"]).reshape(
                    self.num_envs
                )
                infos["executed_steps"] = torch.where(
                    active, executed, torch.zeros_like(executed)
                )
        if self.record_metrics:
            self._record_metrics(reward, infos, active_mask=active)
        self._attach_session_observation(obs)
        dones = terminated | truncated
        if auto_reset and self.auto_reset and dones.any():
            obs, infos = self._auto_reset(dones, obs, infos)
        return obs, reward, terminated, truncated, infos

    def _auto_reset(
        self, dones: torch.Tensor, obs: dict, infos: dict
    ) -> tuple[dict, dict]:
        """Reset finished slots and keep their last step under ``final_info``."""
        final_obs, final_info = obs, infos
        env_idx = dones.nonzero(as_tuple=True)[0].tolist()
        if self.cfg.get("is_eval", False):
            self.update_reset_state_ids(env_idx)
        obs, infos = self.reset(env_idx)
        infos.update(
            final_observation=final_obs,
            final_info=final_info,
            _final_observation=dones,
            _final_info=dones,
            _elapsed_steps=dones,
        )
        return obs, infos

    def chunk_step(
        self, chunk_actions: torch.Tensor | np.ndarray
    ) -> tuple[list[dict], torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
        """Return observations and place aggregate results at chunk end.

        Video runs step one action at a time so the recording has a frame per
        sim step. The reward and done flags stay the chunk totals. Training
        infos carry an execution mask when the runtime reports action counts.
        """
        if chunk_actions.ndim != 3 or chunk_actions.shape[1] == 0:
            raise ValueError("Chunk actions must have shape (N, positive horizon, A).")
        if self.cfg.video_cfg.save_video:
            obs_list = []
            reward = torch.zeros(self.num_envs, dtype=torch.float32)
            terminated = torch.zeros(self.num_envs, dtype=torch.bool)
            truncated = torch.zeros(self.num_envs, dtype=torch.bool)
            already_done = self._done.clone()
            custom_reward_paid = torch.zeros(self.num_envs, dtype=torch.bool)
            latch_custom_reward = (
                self.use_custom_reward
                and not self.use_rel_reward
                and self.ignore_terminations
            )
            terminal_obs: dict[str, Any] | None = None
            executed_action_count = None
            infos = {}
            for index in range(chunk_actions.shape[1]):
                if already_done.all() and obs_list:
                    break
                active = ~already_done
                step_kwargs: dict[str, Any] = {
                    "auto_reset": False,
                    "active_mask": active,
                }
                if latch_custom_reward:
                    step_kwargs["reward_active_mask"] = active & ~custom_reward_paid
                obs, reward_t, terminated_t, truncated_t, infos = self.step(
                    chunk_actions[:, index : index + 1],
                    **step_kwargs,
                )
                obs_list.append(obs)
                reward_mask = (
                    active & ~custom_reward_paid if latch_custom_reward else active
                )
                reward = reward + torch.where(
                    reward_mask, reward_t, torch.zeros_like(reward_t)
                )
                if latch_custom_reward:
                    custom_reward_paid = custom_reward_paid | (reward_t != 0)
                newly_done = (terminated_t | truncated_t) & active
                if self.auto_reset and newly_done.any():
                    if terminal_obs is None:
                        terminal_obs = {
                            k: (
                                None
                                if v is None
                                else (
                                    v.clone()
                                    if isinstance(v, torch.Tensor)
                                    else list(v)
                                )
                            )
                            for k, v in obs.items()
                        }
                    else:
                        done_ids = newly_done.nonzero(as_tuple=True)[0].tolist()
                        for k, v in obs.items():
                            if v is None:
                                continue
                            if isinstance(v, torch.Tensor):
                                terminal_obs[k][newly_done] = v[newly_done]
                            else:
                                for idx in done_ids:
                                    terminal_obs[k][idx] = v[idx]
                terminated = terminated | (terminated_t & active)
                truncated = truncated | (truncated_t & active)
                executed_t = infos.pop("executed_steps", None)
                if executed_t is not None:
                    executed_t = torch.as_tensor(executed_t).reshape(self.num_envs)
                    executed_t = torch.where(
                        active, executed_t, torch.zeros_like(executed_t)
                    )
                    executed_action_count = (
                        executed_t
                        if executed_action_count is None
                        else executed_action_count + executed_t
                    )
                already_done = already_done | terminated | truncated
            self._done = already_done
        else:
            obs_list = None
            terminal_obs = None
            step_kwargs = {"auto_reset": False}
            if self._done.any():
                step_kwargs["active_mask"] = ~self._done
            obs, reward, terminated, truncated, infos = self.step(
                chunk_actions, **step_kwargs
            )
            executed_action_count = infos.pop("executed_steps", None)
            self._done = self._done | terminated | truncated
        dones = terminated | truncated
        if self.auto_reset and dones.any():
            final_obs = (
                terminal_obs
                if terminal_obs is not None
                else (obs if obs_list is None else obs_list[-1])
            )
            obs, infos = self._auto_reset(dones, final_obs, infos)
            if obs_list is not None:
                obs_list[-1] = obs
        shape = (self.num_envs, chunk_actions.shape[1])
        rewards = torch.zeros(shape, dtype=torch.float32)
        terminations = torch.zeros(shape, dtype=torch.bool)
        truncations = torch.zeros(shape, dtype=torch.bool)
        rewards[:, -1] = reward
        terminations[:, -1] = terminated
        truncations[:, -1] = truncated
        if executed_action_count is not None and not self.cfg.get("is_eval", False):
            executed_mask = valid_action_mask_from_counts(
                executed_action_count, chunk_actions.shape[1]
            )
            infos["executed_mask"] = executed_mask
            infos["valid_action_mask"] = executed_mask
        if obs_list is None:
            obs_list = [obs]
        return (
            obs_list,
            rewards,
            terminations,
            truncations,
            [{}] * (len(obs_list) - 1) + [infos],
        )

    def update_reset_state_ids(self, env_idx: list[int] | None = None) -> None:
        """Select grouped seeds, preserving unselected slots and fixed reset IDs."""
        if self.use_fixed_reset_state_ids and hasattr(self, "reset_state_ids"):
            return
        if self.success_seeds is None:
            seeds = torch.randint(
                10000, 200000, (self.num_group,), generator=self._generator
            )
        else:
            indices = (
                torch.arange(self.num_group) + self._current_seed_index
            ) % self.success_seeds.numel()
            seeds = self.success_seeds[indices]
            self._current_seed_index = (
                self._current_seed_index + self.num_group
            ) % self.success_seeds.numel()
        seeds = seeds.repeat_interleave(self.group_size)
        if env_idx is None:
            self.reset_state_ids = seeds
        else:
            self.reset_state_ids[env_idx] = seeds[env_idx]

    def world_topology(self) -> list[dict]:
        """Return the shared World topology through either bridge backend."""
        return self.venv.world_topology()

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Delegate seed validity checks to the runtime."""
        return self.venv.check_seeds(seeds)

    def offload(self, clear_cache: bool = True) -> None:
        """Release the simulator bridge so the worker can free its GPU."""
        self.close(clear_cache)

    def close(self, clear_cache: bool = True) -> None:
        """Release the owned bridge once; repeated calls are harmless."""
        venv, self.venv = self.venv, None
        if venv is not None:
            venv.close(clear_cache)
