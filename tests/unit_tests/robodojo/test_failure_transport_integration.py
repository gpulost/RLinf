# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only failure propagation through RoboDojoEnv and a real Ray actor.

The VectorEnv is a test double; no Isaac, runtime supervisor, EnvWorker or
training runner is exercised. The counter is external to the actor so a retry
cannot be hidden by an actor restart.
"""

import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import ray
import torch

import rlinf.envs.sim.robodojo.robodojo_env as _adapter_module
from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv, _RemoteVectorEnv

_STUB = '''\
from pathlib import Path
import sys

class VectorEnv:
    supports_shared_world = True
    supports_shared_world_groups = True

    def __init__(self, task_config, n_envs, env_seeds):
        self.path = Path(task_config["counter"])
        self.kind = task_config["kind"]
        if task_config.get("constructed"):
            module = sys.modules.get("robodojo_runtime.managed_assets")
            Path(task_config["constructed"]).write_text(str(getattr(module, "__file__", "")))

    def reset(self, env_idx=None, env_seeds=None):
        with self.path.open("a") as out:
            out.write("reset\\n")
        if self.kind == "timeout":
            error = TimeoutError("injected world timeout")
        else:
            error = RuntimeError("Traceback (most recent call last):\\n"
                                 "  File \\\"worker.py\\\", line 1, in reset\\n"
                                 "    raise error\\n"
                                 "_CandidateUnstable: injected")
        error.robodojo_failure = {"phase": "reset", "category": "worker_error",
                                  "state_invalid": True, "cleanup_status": "completed",
                                  "kit_severity": "unknown"}
        raise error

    def close(self, clear_cache=True):
        pass
'''


@pytest.fixture
def stub_root(tmp_path, monkeypatch):
    root = tmp_path / "stub"
    package = root / "robodojo_runtime"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "bridge.py").write_text(_STUB)
    monkeypatch.syspath_prepend(str(root))
    for module in ("robodojo_runtime.bridge", "robodojo_runtime"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    yield root
    for module in ("robodojo_runtime.bridge", "robodojo_runtime"):
        sys.modules.pop(module, None)


def _make_adapter(vector):
    env = RoboDojoEnv.__new__(RoboDojoEnv)
    env.venv = vector
    env.reset_state_ids = torch.tensor([0, 1])
    env._session_ids = None
    return env


@pytest.mark.parametrize("kind", ["timeout", "candidate"])
def test_local_invalid_reset_is_propagated_once(stub_root, tmp_path, kind):
    from robodojo_runtime.bridge import VectorEnv

    counter = tmp_path / "local-counter"
    vector = VectorEnv({"counter": str(counter), "kind": kind}, 2, [0, 1])
    with pytest.raises((RuntimeError, TimeoutError)) as caught:
        _make_adapter(vector).reset(env_seeds=[0, 1])
    assert caught.value.robodojo_failure["state_invalid"] is True
    assert counter.read_text().splitlines() == ["reset"]


@pytest.mark.parametrize("kind", ["timeout", "candidate"])
def test_real_ray_actor_invalid_reset_is_propagated_once(stub_root, tmp_path, monkeypatch, kind):
    if os.environ.get("TEST_RLINF_ROOT"):
        assert Path(_adapter_module.__file__).is_relative_to(Path(os.environ["TEST_RLINF_ROOT"]))
    assert not ray.is_initialized(), "test requires its own process and Ray session"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    counter = tmp_path / "ray-counter"
    # Put the stub on the actor's explicit runtime_env path, without changing
    # the installed runtime or transmitting datasets or model weights.
    env_vars = {"PYTHONPATH": os.pathsep.join([str(stub_root), os.getcwd()]),
                "CUDA_VISIBLE_DEVICES": ""}
    with tempfile.TemporaryDirectory(prefix="rd-failure-ray-", dir="/tmp") as ray_temp:
        vector = None
        try:
            ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False,
                     _temp_dir=ray_temp, logging_level="ERROR")
            vector = _RemoteVectorEnv({"counter": str(counter), "kind": kind}, 2, [0, 1], env_vars)
            with pytest.raises(ray.exceptions.RayTaskError) as caught:
                _make_adapter(vector).reset(env_seeds=[0, 1])
            cause = caught.value.cause
            assert isinstance(cause, TimeoutError if kind == "timeout" else RuntimeError)
            assert cause.robodojo_failure["state_invalid"] is True
            assert counter.read_text().splitlines() == ["reset"]
        finally:
            try:
                if vector is not None:
                    vector.close(False)
            finally:
                ray.shutdown()


def test_real_owner_checks_managed_asset_tree_before_constructing_vector(stub_root, tmp_path, monkeypatch):
    import hashlib
    import json

    assert not ray.is_initialized()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    asset_root = tmp_path / "managed"
    asset_root.mkdir()
    receipt = asset_root / "mass.json"
    receipt.write_text("verified")
    key = "Assets/Object/example/object.usdz"
    profiles = {key: {"receipt": str(receipt), "source": str(tmp_path / "source.usdz")}}
    sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    (asset_root / "derived-provenance.json").write_text(
        json.dumps({key: {"authorization": {"mass_receipt_sha256": sha}, "mass_receipt_sha256": sha}})
    )
    (asset_root / "asset-config.json").write_text(
        json.dumps({"schema": "robodojo.asset-profiles.v1", "rigid_mass_profiles": profiles})
    )
    marker = tmp_path / "constructed"
    cfg = {"counter": str(tmp_path / "counter"), "constructed": str(marker), "kind": "timeout"}
    runtime = os.environ.get("TEST_ROBODOJO_RUNTIME")
    worker_paths = [str(stub_root), os.getcwd()]
    if runtime:
        # Use the actual validator from the paired checkout and keep only the
        # simulator bridge stubbed in this CPU-only actor.
        worker_paths.append(runtime)
        (stub_root / "robodojo_runtime/__init__.py").write_text(
            "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n"
        )
    owner_env = {"PYTHONPATH": os.pathsep.join(worker_paths),
                 "CUDA_VISIBLE_DEVICES": "", "ROBODOJO_ASSETS_ROOT": str(asset_root)}
    with tempfile.TemporaryDirectory(prefix="rd-managed-ray-", dir="/tmp") as ray_temp:
        vector = None
        try:
            ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False,
                     _temp_dir=ray_temp, logging_level="ERROR")
            with pytest.raises(ray.exceptions.RayActorError, match="requires task_config.rigid_mass_profiles"):
                _RemoteVectorEnv(cfg, 1, [0], owner_env)
            assert not marker.exists()
            vector = _RemoteVectorEnv({**cfg, "rigid_mass_profiles": profiles}, 1, [0], owner_env)
            assert marker.exists()
            if runtime:
                assert Path(marker.read_text()).resolve() == Path(runtime).resolve() / "robodojo_runtime/managed_assets.py"
        finally:
            if vector is not None:
                vector.close(False)
            ray.shutdown()


def _recovery_adapter(assets, worker_info):
    from omegaconf import OmegaConf

    env = RoboDojoEnv.__new__(RoboDojoEnv)
    env.cfg = OmegaConf.create({
        "assets_path": str(assets) if assets is not None else None,
        "task_config": {"shared_world_startup_retry": True, "counter": "unused", "kind": "timeout"},
    })
    env.seed_offset = 0
    env.num_envs = 2
    env.reset_state_ids = torch.tensor([0, 1])
    env.worker_info = worker_info
    return env


@pytest.fixture
def recovery_assets(tmp_path, monkeypatch):
    requested = tmp_path / "requested"
    robot = requested / "Assets" / "Robots" / "fixture"
    robot.mkdir(parents=True)
    (robot / "curobo_tmp.yml").write_text("asset_root: ${ASSETS_PATH}")
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path / "prior"))
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    return requested, robot / "curobo.yml", str(tmp_path / "prior")


def test_opt_in_startup_retry_requires_capable_local_runtime(stub_root, recovery_assets):
    requested, generated, original_root = recovery_assets
    with pytest.raises(RuntimeError, match="does not support shared_world_startup_retry"):
        _recovery_adapter(requested, None)._init_env()
    assert not generated.exists()
    assert os.environ["ROBODOJO_ASSETS_ROOT"] == original_root
    assert "OMNI_KIT_ACCEPT_EULA" not in os.environ


@pytest.mark.parametrize(("capable", "inherited"), [(False, False), (False, True), (True, True)])
def test_ray_owner_checks_recovery_before_preparing_assets(stub_root, recovery_assets, monkeypatch, capable, inherited):
    requested, generated, original_root = recovery_assets
    if inherited:
        original_root = str(requested)
        monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", original_root)
    if capable:
        bridge = stub_root / "robodojo_runtime" / "bridge.py"
        bridge.write_text(bridge.read_text().replace("class VectorEnv:", "class VectorEnv:\n    supports_shared_world_startup_retry = True"))

    def with_stub(config, n_envs, seeds, env_vars):
        return _RemoteVectorEnv(config, n_envs, seeds, {
            **env_vars, "PYTHONPATH": os.pathsep.join([str(stub_root), os.getcwd()]), "CUDA_VISIBLE_DEVICES": "",
        })

    monkeypatch.setattr(_adapter_module, "_RemoteVectorEnv", with_stub)
    assert not ray.is_initialized()
    with tempfile.TemporaryDirectory(prefix="rd-startup-check-", dir="/tmp") as ray_temp:
        try:
            ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False,
                     _temp_dir=ray_temp, logging_level="ERROR")
            env = _recovery_adapter(None if inherited else requested, object())
            if capable:
                peer = _recovery_adapter(None if inherited else requested, object())
                with ThreadPoolExecutor(2) as pool:
                    futures = [pool.submit(owner._init_env) for owner in (env, peer)]
                    for future in futures:
                        future.result()
                env.venv.close(False)
                peer.venv.close(False)
                assert generated.read_text() == f"asset_root: {requested}"
                assert not tuple(generated.parent.glob(".*.tmp"))
            else:
                with pytest.raises(ray.exceptions.RayActorError, match="does not support shared_world_startup_retry"):
                    env._init_env()
                assert not generated.exists()
            assert os.environ["ROBODOJO_ASSETS_ROOT"] == original_root
            assert "OMNI_KIT_ACCEPT_EULA" not in os.environ
        finally:
            ray.shutdown()
