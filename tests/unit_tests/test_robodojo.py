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

"""Unit tests for RoboDojoEnv in-process and Ray-backed runtime bridges."""

import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from rlinf.envs.sim.robodojo import robodojo_env as mod
from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv, _RemoteVectorEnv


def _make_cfg(assets_path: str | None = None, *, random_task: bool = True):
    return OmegaConf.create(
        {
            "seed": 0,
            "is_eval": True,
            "use_fixed_reset_state_ids": True,
            "group_size": 1,
            "max_episode_steps": 10,
            "max_steps_per_rollout_epoch": 10,
            "use_rel_reward": False,
            "use_custom_reward": False,
            "reward_coef": 1.0,
            "auto_reset": False,
            "ignore_terminations": False,
            "video_cfg": {"save_video": False},
            "init_params": {"use_wrist_cam": False},
            "assets_path": assets_path,
            "task_config": {
                "task_name": "put_bottles_into_dustbin",
                "random": random_task,
            },
        }
    )


def _fake_obs(n_envs: int) -> list[dict]:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    state = np.zeros((6,), dtype=np.float32)
    return [
        {"full_image": image, "state": state, "instruction": "put bottles"}
        for _ in range(n_envs)
    ]


class _FakeVectorEnv:
    def __init__(self, task_config, n_envs, env_seeds):
        self.task_config = task_config
        self.n_envs = n_envs
        self.env_seeds = list(env_seeds)
        self.assets_root_at_init = os.environ.get("ROBODOJO_ASSETS_ROOT")
        self.closed_calls: list[bool] = []
        self.check_seeds_calls: list[list[int]] = []
        self.reset_calls: list[tuple] = []

    def check_seeds(self, seeds):
        self.check_seeds_calls.append(list(seeds))
        return [True for _ in seeds]

    def reset(self, env_idx=None, env_seeds=None):
        self.reset_calls.append((env_idx, env_seeds))

    def get_obs(self):
        return _fake_obs(self.n_envs)

    def step(self, actions):
        n = self.n_envs
        return (
            _fake_obs(n),
            np.zeros((n,), dtype=np.float32),
            np.zeros((n,), dtype=bool),
            np.zeros((n,), dtype=bool),
            [{"success": False} for _ in range(n)],
        )

    def close(self, clear_cache=True):
        self.closed_calls.append(clear_cache)


def _install_fake_robodojo_runtime(monkeypatch):
    bridge_mod = types.ModuleType("robodojo_runtime.bridge")
    bridge_mod.VectorEnv = _FakeVectorEnv
    pkg_mod = types.ModuleType("robodojo_runtime")
    pkg_mod.bridge = bridge_mod
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg_mod)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge_mod)


class _FakeActorHandle:
    def __init__(self, *, ready_exc: BaseException | None = None):
        self.ready_exc = ready_exc
        self.calls: list[tuple] = []
        self.ready = SimpleNamespace(remote=self._ready)
        self.reset = SimpleNamespace(remote=self._reset)
        self.get_obs = SimpleNamespace(remote=self._get_obs)
        self.step = SimpleNamespace(remote=self._step)
        self.check_seeds = SimpleNamespace(remote=self._check_seeds)
        self.close = SimpleNamespace(remote=self._close)

    def _ready(self):
        self.calls.append(("ready",))
        if self.ready_exc is not None:
            return ("raise", self.ready_exc)
        return ("ok", None)

    def _reset(self, env_idx=None, env_seeds=None):
        self.calls.append(("reset", env_idx, env_seeds))
        return ("ok", None)

    def _get_obs(self):
        self.calls.append(("get_obs",))
        return ("ok", _fake_obs(1))

    def _step(self, actions):
        self.calls.append(("step", actions.shape))
        return (
            "ok",
            (
                _fake_obs(1),
                np.zeros((1,), dtype=np.float32),
                np.zeros((1,), dtype=bool),
                np.zeros((1,), dtype=bool),
                [{"success": False}],
            ),
        )

    def _check_seeds(self, seeds):
        self.calls.append(("check_seeds", list(seeds)))
        return ("ok", [True for _ in seeds])

    def _close(self, clear_cache=True):
        self.calls.append(("close", clear_cache))
        return ("ok", None)


_FAKE_NODE_ID = "1" * 56


def _patch_ray_actor(monkeypatch, actor: _FakeActorHandle):
    spawned: list[dict] = []
    killed: list[tuple] = []
    state = {"initialized": True}

    def fake_options(**opts):
        def fake_remote(task_config, n_envs, env_seeds):
            spawned.append(
                {
                    "opts": opts,
                    "task_config": task_config,
                    "n_envs": n_envs,
                    "env_seeds": list(env_seeds),
                }
            )
            return actor

        return SimpleNamespace(remote=fake_remote)

    def fake_get(ref):
        status, payload = ref
        if status == "raise":
            raise payload
        return payload

    def fake_kill(handle, no_restart=False):
        killed.append((handle, no_restart))

    monkeypatch.setattr(mod.RoboDojoProcess, "options", staticmethod(fake_options))
    monkeypatch.setattr(
        mod.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_node_id=lambda: _FAKE_NODE_ID),
    )
    monkeypatch.setattr(mod.ray, "get", fake_get)
    monkeypatch.setattr(mod.ray, "kill", fake_kill)
    monkeypatch.setattr(mod.ray, "is_initialized", lambda: state["initialized"])
    return spawned, killed, state


def test_robodojo_in_process_mode_uses_direct_vector_env_without_ray(
    monkeypatch, tmp_path
):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT")
    monkeypatch.setattr(
        mod.ray,
        "get",
        lambda *_args, **_kwargs: pytest.fail("Ray must not be called in-process"),
    )
    monkeypatch.setattr(
        mod.ray,
        "kill",
        lambda *_args, **_kwargs: pytest.fail("Ray must not be called in-process"),
    )

    assets_dir = tmp_path / "assets_root"
    assets_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    curobo_roots: list[str] = []
    monkeypatch.setattr(
        mod, "_create_curobo_configs", lambda root: curobo_roots.append(root)
    )

    env = RoboDojoEnv(
        _make_cfg(assets_path="assets_root"),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    assert isinstance(env.venv, _FakeVectorEnv)
    expected_root = str(assets_dir.resolve())
    assert curobo_roots == [expected_root]
    assert env.venv.assets_root_at_init == expected_root
    assert os.environ["ROBODOJO_ASSETS_ROOT"] == expected_root

    venv = env.venv
    env.offload(clear_cache=False)
    env.close(clear_cache=True)
    assert env.venv is None
    assert venv.closed_calls == [False]


def test_robodojo_close_is_idempotent_when_bridge_close_raises(monkeypatch):
    class _FailingCloseVectorEnv(_FakeVectorEnv):
        def close(self, clear_cache=True):
            super().close(clear_cache)
            raise RuntimeError("bridge close failed")

    bridge_mod = types.ModuleType("robodojo_runtime.bridge")
    bridge_mod.VectorEnv = _FailingCloseVectorEnv
    pkg_mod = types.ModuleType("robodojo_runtime")
    pkg_mod.bridge = bridge_mod
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg_mod)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge_mod)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    env = RoboDojoEnv(
        _make_cfg(assets_path=None),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )
    venv = env.venv

    with pytest.raises(RuntimeError, match="bridge close failed"):
        env.close(clear_cache=False)
    assert env.venv is None

    env.close(clear_cache=True)
    assert venv.closed_calls == [False]


def test_robodojo_worker_mode_uses_remote_vector_env(monkeypatch, tmp_path):
    actor = _FakeActorHandle()
    spawned, killed, _ray_state = _patch_ray_actor(monkeypatch, actor)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    assets_dir = tmp_path / "assets_root"
    assets_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    env = RoboDojoEnv(
        _make_cfg(assets_path="assets_root"),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=SimpleNamespace(rank=0),
        record_metrics=False,
    )

    assert isinstance(env.venv, _RemoteVectorEnv)
    assert len(spawned) == 1
    strategy = spawned[0]["opts"]["scheduling_strategy"]
    assert strategy.node_id == _FAKE_NODE_ID
    assert strategy.soft is False
    assert spawned[0]["opts"]["runtime_env"]["env_vars"]["ROBODOJO_ASSETS_ROOT"] == str(
        assets_dir.resolve()
    )
    assert ("ready",) in actor.calls
    obs, _infos = env.reset()
    assert obs["main_images"].shape == (1, 4, 4, 3)
    assert any(call[0] == "reset" for call in actor.calls)
    assert ("get_obs",) in actor.calls

    env.close(clear_cache=False)
    env.close(clear_cache=True)
    assert env.venv is None
    assert ("close", False) in actor.calls
    assert killed == [(actor, True)]

    # Closing after Ray shuts down must be a safe no-op.
    actor2 = _FakeActorHandle()
    _spawned2, killed2, ray_state2 = _patch_ray_actor(monkeypatch, actor2)
    remote = _RemoteVectorEnv({}, 1, [0], {})
    actor2.calls.clear()
    ray_state2["initialized"] = False
    remote.close(clear_cache=True)
    assert actor2.calls == []
    assert killed2 == []


def test_remote_vector_env_kills_actor_when_ready_fails(monkeypatch):
    actor = _FakeActorHandle(ready_exc=RuntimeError("bridge boot failed"))
    _spawned, killed, _state = _patch_ray_actor(monkeypatch, actor)

    with pytest.raises(RuntimeError, match="bridge boot failed"):
        _RemoteVectorEnv({}, 1, [0], {})

    assert killed == [(actor, True)]


def test_robodojo_subclass_can_override_init_reset_state_ids(monkeypatch):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    class _CustomRoboDojoEnv(RoboDojoEnv):
        def _init_reset_state_ids(self) -> None:
            self.reset_state_ids = np.array([42], dtype=np.int64)

    env = _CustomRoboDojoEnv(
        _make_cfg(assets_path=None, random_task=False),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    assert isinstance(env.venv, _FakeVectorEnv)
    assert env.reset_state_ids.tolist() == [42]
    env.close(clear_cache=False)


def test_robodojo_empty_assets_path_does_not_resolve_cwd(monkeypatch):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    curobo_roots: list[str] = []
    monkeypatch.setattr(
        mod, "_create_curobo_configs", lambda root: curobo_roots.append(root)
    )

    env = RoboDojoEnv(
        _make_cfg(assets_path=""),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    assert curobo_roots == []
    assert env.venv.assets_root_at_init == ""
    env.close(clear_cache=False)


def test_robodojo_in_process_reset_retries_unstable_scene(monkeypatch):
    class UnStableError(RuntimeError):
        pass

    class _FlakyVectorEnv(_FakeVectorEnv):
        def __init__(self, task_config, n_envs, env_seeds):
            super().__init__(task_config, n_envs, env_seeds)
            self.attempts = 0

        def reset(self, env_idx=None, env_seeds=None):
            self.attempts += 1
            super().reset(env_idx=env_idx, env_seeds=env_seeds)
            if self.attempts == 1:
                raise UnStableError("layout drifted")

    bridge_mod = types.ModuleType("robodojo_runtime.bridge")
    bridge_mod.VectorEnv = _FlakyVectorEnv
    pkg_mod = types.ModuleType("robodojo_runtime")
    pkg_mod.bridge = bridge_mod
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg_mod)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge_mod)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)

    env = RoboDojoEnv(
        _make_cfg(assets_path=None),
        num_envs=1,
        seed_offset=0,
        total_num_processes=1,
        worker_info=None,
        record_metrics=False,
    )

    obs, _infos = env.reset()
    assert env.venv.attempts == 2
    assert obs["main_images"].shape == (1, 4, 4, 3)
    env.close(clear_cache=False)


def test_robodojo_in_process_never_retries_invalid_vector(monkeypatch):
    class UnStableError(RuntimeError):
        pass

    class _InvalidVectorEnv(_FakeVectorEnv):
        def reset(self, env_idx=None, env_seeds=None):
            super().reset(env_idx=env_idx, env_seeds=env_seeds)
            error = UnStableError("layout drifted")
            error.robodojo_failure = {"state_invalid": True}
            raise error

    bridge_mod = types.ModuleType("robodojo_runtime.bridge")
    bridge_mod.VectorEnv = _InvalidVectorEnv
    pkg_mod = types.ModuleType("robodojo_runtime")
    pkg_mod.bridge = bridge_mod
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg_mod)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge_mod)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _root: None)
    env = RoboDojoEnv(_make_cfg(), num_envs=1, seed_offset=0,
                      total_num_processes=1, worker_info=None, record_metrics=False)
    with pytest.raises(UnStableError, match="layout drifted") as caught:
        env.reset()
    assert caught.value.robodojo_failure["state_invalid"] is True
    assert len(env.venv.reset_calls) == 1
    env.close(clear_cache=False)


def test_shared_world_overlay_composes_for_train_and_eval(monkeypatch, tmp_path):
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from omegaconf.errors import InterpolationKeyError

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path))
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setattr(mod, "_create_curobo_configs", lambda _: None)
    overrides = [
        "+env@env.train=robodojo_shared_world_fastreset",
        "+env@env.eval=robodojo_shared_world_fastreset",
    ]
    with initialize_config_dir(
        config_dir=str(root / "examples/embodiment/config"), version_base=None
    ):
        name = "robodojo_put_bottles_into_dustbin_ppo_openpi_pi05"
        missing = compose(config_name=name, overrides=overrides)
        with pytest.raises(InterpolationKeyError):
            _ = missing.env.train.task_config.task_name
        cfg = compose(config_name=name, overrides=[*overrides, "+robodojo_task=insert_key"])
    for split in (cfg.env.train, cfg.env.eval):
        assert split.task_config.task_name == "insert_key"
        assert split.task_config.random is True and split.seeds_path is None
        assert split.total_num_envs == split.task_config.shared_world_lanes_per_world == 2
        assert split.task_config.shared_world_reset_mode == "reset_dr_fast"
        assert split.task_config.shared_world_timeouts.call > split.task_config.shared_world_camera_timeout_s
        env = RoboDojoEnv(split, 2, 0, 1, None)
        assert env.venv.task_config["layout_rng_seed"] == split.seed
        env.close()
    cfg.env.eval.task_config.random = False
    with pytest.raises(ValueError, match="env.seeds_path"):
        RoboDojoEnv(cfg.env.eval, 2, 0, 1, None)
    manifest = tmp_path / "replay.json"
    manifest.write_text('{"insert_key": {"success_seeds": [0, 2]}}')
    cfg.env.eval.seeds_path = str(manifest)
    env = RoboDojoEnv(cfg.env.eval, 2, 0, 1, None)
    assert sorted(env.venv.env_seeds) == [0, 2]
    env.close()


def test_explicit_manifest_missing_task_errors_before_simulator_start(tmp_path, caplog):
    cfg = _make_cfg(random_task=True)
    manifest = tmp_path / "seeds.json"
    manifest.write_text('{"other": {"success_seeds": [1]}}')
    cfg.seeds_path = str(manifest)
    with pytest.raises(KeyError) as caught:
        RoboDojoEnv(cfg, 1, 0, 1, None)
    assert caught.value.args == (cfg.task_config.task_name,)
    diagnostics = "\n".join(getattr(caught.value, "__notes__", [])) or caplog.text
    assert "is missing from seeds_path" in diagnostics


def test_missing_seed_key_logs_diagnostic_when_exception_has_no_add_note(tmp_path, monkeypatch, caplog):
    class LegacyKeyError(KeyError):
        @property
        def add_note(self):
            raise AttributeError("pre-3.11")

    class Manifest(dict):
        def __missing__(self, key):
            raise LegacyKeyError(key)

    manifest = tmp_path / "seeds.json"
    manifest.write_text("{}")
    cfg = _make_cfg(random_task=True)
    cfg.seeds_path = str(manifest)
    monkeypatch.setattr(mod.json, "load", lambda stream: Manifest())
    with pytest.raises(LegacyKeyError) as caught:
        RoboDojoEnv(cfg, 1, 0, 1, None)
    assert caught.value.args == (cfg.task_config.task_name,)
    assert "is missing from seeds_path" in caplog.text


@pytest.mark.parametrize("entry", ["{}", '{"success_seeds": null}'])
@pytest.mark.parametrize("fast_reset", [True, False])
def test_seed_manifest_optional_list_preserves_random_mode(tmp_path, monkeypatch, entry, fast_reset):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    manifest = tmp_path / "seeds.json"
    manifest.write_text('{"put_bottles_into_dustbin":' + entry + "}")
    cfg = _make_cfg(random_task=True)
    if fast_reset:
        cfg.task_config.shared_world = True
        cfg.task_config.shared_world_reset_mode = "reset_dr_fast"
    cfg.seeds_path = str(manifest)
    env = RoboDojoEnv(cfg, 1, 0, 1, None)
    assert env.success_seeds is None
    env.close()
    cfg.task_config.random = False
    with pytest.raises(ValueError, match="env.seeds_path must list them"):
        RoboDojoEnv(cfg, 1, 0, 1, None)


def test_fastreset_replay_manifest_never_silently_changes_layout(tmp_path, monkeypatch):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    cfg = _make_cfg()
    cfg.task_config.shared_world = True
    cfg.task_config.shared_world_reset_mode = "reset_dr_fast"
    manifest = tmp_path / "seeds.json"
    cfg.seeds_path = str(manifest)
    manifest.write_text('{"put_bottles_into_dustbin":{"success_seeds":[9,3]}}')
    with pytest.raises(ValueError, match="random=false to replay"):
        RoboDojoEnv(cfg, 2, 0, 1, None)
    cfg.task_config.random = False
    env = RoboDojoEnv(cfg, 2, 0, 1, None)
    assert sorted(env.venv.env_seeds) == [3, 9]
    env.close()
    for invalid in ("[0.9]", "[true]", "[-1]", "[[0]]", "0"):
        manifest.write_text('{"put_bottles_into_dustbin":{"success_seeds":' + invalid + "}}")
        with pytest.raises(ValueError, match="nonnegative integer layout indices"):
            RoboDojoEnv(cfg, 1, 0, 1, None)

    # Candidate and independent World users keep their existing manifest contract.
    manifest.write_text('{"put_bottles_into_dustbin":{"success_seeds":[0.9,true]}}')
    cfg.task_config.random = True
    for shared, mode in [(False, "reset_dr_fast"), (True, "candidate")]:
        cfg.task_config.shared_world = shared
        cfg.task_config.shared_world_reset_mode = mode
        env = RoboDojoEnv(cfg, 2, 0, 1, None)
        assert sorted(env.venv.env_seeds) == [0, 1]
        env.close()


@pytest.mark.parametrize(
    "custom_reward, expected_rewards",
    [(True, [[0.0, 2.0], [0.0, 0.0]]), (False, [[0.0, 0.75], [0.0, 0.25]])],
)
def test_success_within_chunk_resets_one_lane_and_preserves_reward(
    monkeypatch, custom_reward, expected_rewards
):
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    _install_fake_robodojo_runtime(monkeypatch)
    cfg = _make_cfg()
    cfg.is_eval = False
    cfg.auto_reset = True
    cfg.use_custom_reward = custom_reward
    cfg.use_rel_reward = True
    cfg.reward_coef = 2.0
    cfg.task_config.shared_world = True
    env = RoboDojoEnv(cfg, 2, 0, 1, None)
    try:
        obs, _ = env.reset()
        initial = obs["session_ids"]
        # The native lane succeeded at its time limit on the first action.
        # The other lane completed both actions and is still active.
        monkeypatch.setattr(
            env.venv,
            "step",
            lambda actions: (
                _fake_obs(2),
                np.array([0.75, 0.25]),
                np.array([True, False]),
                np.array([True, False]),
                [{"success": True, "executed_steps": 1}, {"success": False, "executed_steps": 2}],
            ),
        )
        observations, rewards, terms, truncs, infos = env.chunk_step(np.zeros((2, 2, 6)))
        assert rewards.tolist() == expected_rewards
        assert terms.tolist() == [[False, True], [False, False]] and not truncs.any()
        assert infos[0]["valid_action_mask"].tolist() == [[True, False], [True, True]]
        assert infos[0]["_final_info"].tolist() == [True, False]
        assert infos[0]["final_observation"]["session_ids"] == initial
        assert infos[0]["final_observation"]["current_action_steps"].tolist() == [1, 2]
        assert observations[0]["session_ids"][0] != initial[0]
        assert observations[0]["session_ids"][1] == initial[1]
        assert observations[0]["current_action_steps"].tolist() == [0, 2]
    finally:
        env.close()


@pytest.mark.parametrize("schema", ["legacy", "v1"])
@pytest.mark.parametrize("owner", ["local", "ray"])
def test_managed_asset_tree_requires_explicit_profiles(tmp_path, monkeypatch, schema, owner):
    import hashlib
    import json

    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", "")
    cfg = _make_cfg(assets_path=str(tmp_path))
    task = cfg.task_config.task_name
    planner_calls = []
    monkeypatch.setattr(mod, "_create_curobo_configs", planner_calls.append)
    spawned, _, _ = _patch_ray_actor(monkeypatch, _FakeActorHandle())
    worker = None if owner == "local" else object()
    key = "Assets/Object/body/object.usdz"
    receipt = tmp_path / "mass.json"
    receipt.write_bytes(b"verified receipt")
    profiles = {key: {"source": str(tmp_path / "official.usdz"), "receipt": str(receipt)}}
    source_hash = hashlib.sha256(receipt.read_bytes()).hexdigest()
    record = {"mass_receipt_sha256": source_hash}
    if schema == "v1":
        record["authorization"] = {"mass_receipt_sha256": source_hash}
        settings = {"schema": "robodojo.asset-profiles.v1", "rigid_mass_profiles": profiles}
    else:
        settings = {task: {"rigid_mass_profiles": profiles}}
    (tmp_path / "asset-config.json").write_text(json.dumps(settings))
    (tmp_path / "derived-provenance.json").write_text(json.dumps({key: record}))

    for supplied in (None, {}, {key: {**profiles[key], "receipt": "/wrong"}}, {**profiles, "extra": profiles[key]}):
        if supplied is not None:
            cfg.task_config.rigid_mass_profiles = supplied
        with pytest.raises(ValueError, match="requires task_config.rigid_mass_profiles"):
            RoboDojoEnv(cfg, 1, 0, 1, worker)
    assert not planner_calls and not spawned

    cfg.task_config.rigid_mass_profiles = profiles
    env = RoboDojoEnv(cfg, 1, 0, 1, worker)
    actual = spawned[0]["task_config"] if worker else env.venv.task_config
    assert actual["rigid_mass_profiles"] == profiles
    env.close()
    receipt.write_bytes(b"another calibration")
    with pytest.raises(ValueError, match="mass receipt differs"):
        RoboDojoEnv(cfg, 1, 0, 1, worker)
    if schema == "legacy":
        cfg.task_config.task_name = "another_task"
        with pytest.raises(ValueError, match="no configuration for task"):
            RoboDojoEnv(cfg, 1, 0, 1, worker)


def test_managed_asset_markers_fail_closed_and_official_material_config_is_allowed(tmp_path):
    import json

    task = {"task_name": "one"}
    mod._validate_managed_asset_profiles(tmp_path, task)
    cfg = tmp_path / "asset-config.json"
    cfg.write_text(json.dumps({"one": {"mdl_export_overrides": {"a": "b"}}}))
    mod._validate_managed_asset_profiles(tmp_path, task)
    cfg.write_text('{"schema":"robodojo.asset-profiles.v1","rigid_mass_profiles":{}}')
    with pytest.raises(ValueError, match="Incomplete managed asset tree"):
        mod._validate_managed_asset_profiles(tmp_path, task)
    cfg.unlink()
    (tmp_path / "derived-provenance.json").write_text('{"one": {}}')
    with pytest.raises(ValueError, match="Incomplete managed asset tree"):
        mod._validate_managed_asset_profiles(tmp_path, task)
    cfg.write_text('{"one": {}, "one": {}}')
    with pytest.raises(ValueError, match="Duplicate key"):
        mod._validate_managed_asset_profiles(tmp_path, task)


def test_managed_asset_validation_delegates_to_runtime(monkeypatch, tmp_path):
    from unittest.mock import Mock

    shared = types.ModuleType("robodojo_runtime.managed_assets")
    shared.validate_managed_asset_profiles = Mock()
    monkeypatch.setitem(sys.modules, "robodojo_runtime.managed_assets", shared)
    cfg = {"task_name": "example"}
    mod._validate_managed_asset_profiles(tmp_path, cfg)
    shared.validate_managed_asset_profiles.assert_called_once_with(tmp_path, cfg)


def test_adapter_validates_config_source_root_before_vector_creation(monkeypatch, tmp_path):
    _install_fake_robodojo_runtime(monkeypatch)
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    (tmp_path / "derived-provenance.json").write_text('{"asset": {}}')
    cfg = _make_cfg()
    cfg.task_config.source_root = str(tmp_path)
    with pytest.raises(ValueError, match="Incomplete managed asset tree"):
        RoboDojoEnv(cfg, 1, 0, 1, None)
