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

"""CPU contract checks for the two RoboDojo bridge placement modes."""

import sys
import types

import pytest
from omegaconf import OmegaConf

from rlinf.envs.sim.robodojo import robodojo_env as adapter


@pytest.mark.parametrize("remote", [False, True])
def test_bridge_placement_and_lane_offset(monkeypatch, tmp_path, remote):
    calls = {"constructed": [], "closed": [], "killed": []}
    assets = tmp_path / "assets"
    assets.mkdir()
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    monkeypatch.setattr(adapter, "_create_curobo_configs", lambda path: None)

    class FakeVectorEnv:
        def __init__(self, task_config, n_envs, env_seeds):
            calls["constructed"].append((task_config, n_envs, env_seeds))

        def world_topology(self):
            return [{"pid": 123, "lanes": 8}]

        def close(self, clear_cache=True):
            calls["closed"].append(clear_cache)

    pkg = types.ModuleType("robodojo_runtime")
    bridge = types.ModuleType("robodojo_runtime.bridge")
    bridge.VectorEnv = FakeVectorEnv
    monkeypatch.setitem(sys.modules, "robodojo_runtime", pkg)
    monkeypatch.setitem(sys.modules, "robodojo_runtime.bridge", bridge)

    class RemoteCall:
        def __init__(self, fn):
            self.remote = fn

    class FakeActor:
        def __init__(self, config, n_envs, seeds):
            self.venv = FakeVectorEnv(config, n_envs, seeds)
            self.ready = RemoteCall(lambda: None)
            self.close = RemoteCall(self.venv.close)
            self.world_topology = RemoteCall(self.venv.world_topology)

    class RemoteOptions:
        def __init__(self, **kwargs):
            calls["remote_options"] = kwargs

        def remote(self, config, n_envs, seeds):
            return FakeActor(config, n_envs, seeds)

    monkeypatch.setattr(adapter, "RoboDojoProcess", types.SimpleNamespace(options=RemoteOptions))
    monkeypatch.setattr(adapter.ray, "get", lambda x: x)
    monkeypatch.setattr(adapter.ray, "get_runtime_context", lambda: types.SimpleNamespace(get_node_id=lambda: "a" * 56))
    monkeypatch.setattr(adapter.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(adapter.ray, "kill", lambda actor, no_restart: calls["killed"].append(actor))

    cfg = OmegaConf.create({
        "seed": 12, "group_size": 1, "auto_reset": False,
        "ignore_terminations": False, "use_rel_reward": False,
        "use_custom_reward": False, "use_fixed_reset_state_ids": False,
        "assets_path": str(assets),
        "task_config": {"task_name": "general_pickup", "random": True,
                        "shared_world": True, "layout_rng_seed": 23,
                        "layout_rng_lane_offset": 4},
    })
    env = adapter.RoboDojoEnv(cfg, 8, 3, 8, object() if remote else None)
    config, n_envs, seeds = calls["constructed"][0]
    assert n_envs == 8 and len(seeds) == 8
    assert config["layout_rng_seed"] == 23
    assert config["layout_rng_lane_offset"] == 28
    assert env.world_topology() == [{"pid": 123, "lanes": 8}]
    if remote:
        env_vars = calls["remote_options"]["runtime_env"]["env_vars"]
        assert env_vars["OMNI_KIT_ACCEPT_EULA"] == "YES"
        assert env_vars["ROBODOJO_ASSETS_ROOT"] == str(assets.resolve())
    else:
        import os
        assert os.environ["OMNI_KIT_ACCEPT_EULA"] == "YES"
        assert os.environ["ROBODOJO_ASSETS_ROOT"] == str(assets.resolve())
    env.close()
    env.close()
    assert calls["closed"] == [True]
    assert len(calls["killed"]) == int(remote)
