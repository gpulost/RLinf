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

"""Exercise the opt-in Hydra preset against the CPU World supervisor."""

import os
from contextlib import ExitStack
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

EMBODIED = Path(__file__).resolve().parents[3] / "examples/embodiment"
PLAIN = "robodojo_shared_world_fastreset"
ROLLING = "robodojo_shared_world_fastreset_rolling"


def compose_env(monkeypatch, preset):
    monkeypatch.setenv("EMBODIED_PATH", str(EMBODIED))
    monkeypatch.setenv("REPO_PATH", str(EMBODIED.parents[1]))
    with initialize_config_dir(version_base=None, config_dir=str(EMBODIED / "config")):
        cfg = compose(
            config_name="robodojo_put_bottles_into_dustbin_ppo_openpi_pi05",
            overrides=[
                f"+env@env.train={preset}",
                f"+env@env.eval={preset}",
                "+robodojo_task=insert_key",
            ],
        )
    return OmegaConf.to_container(cfg.env, resolve=True)


def test_gate_is_opt_in_and_requires_explicit_root(monkeypatch, tmp_path):
    monkeypatch.delenv("ROBODOJO_WORLD_LOG_ROOT", raising=False)
    plain = compose_env(monkeypatch, PLAIN)
    with pytest.raises(InterpolationResolutionError, match="ROBODOJO_WORLD_LOG_ROOT"):
        compose_env(monkeypatch, ROLLING)

    monkeypatch.setenv("ROBODOJO_WORLD_LOG_ROOT", str(tmp_path))
    gated = compose_env(monkeypatch, ROLLING)
    for split in ("train", "eval"):
        monitor = gated[split]["task_config"].pop("shared_world_log_monitor")
        assert monitor == {
            "directory": str(tmp_path),
            "retention": "rolling",
            "max_bytes": 64 * 1024**2,
        }
        assert gated[split] == plain[split]


# Reconstructed Kit startup messages with synthetic timestamps. Emitted inside
# the real supervisor's spawned CPU worker before the first RPC response.
def emit_boot_message(channel, config, n_envs):
    message = (
        f"2026-01-01T00:00:00Z [5ms] [Error] [{config['source']}] {config['message']}\n"
    ).encode()
    try:
        if config.get("file_only"):
            Path(config["file_only"]).write_bytes(message)
        else:
            os.write(2, message)
        channel.send((True, None))
        while True:
            op = channel.recv()[0]
            channel.send((True, os.getpid()))
            if op == "close":
                return
    except (EOFError, OSError, ValueError):
        return


@pytest.mark.parametrize(
    "source,message",
    [
        (
            "omni.kit.loop-isaac.plugin",
            "Failed to find existing message queue 'messageBus', created = true",
        ),
        ("carb.progress.plugin", "Asset event missing the AssetId event, ignoring"),
    ],
)
def test_startup_errors_in_inherited_streams_fail_closed(
    monkeypatch, tmp_path, source, message
):
    lifecycle = pytest.importorskip("robodojo_runtime.worker_lifecycle")
    monkeypatch.setenv("ROBODOJO_WORLD_LOG_ROOT", str(tmp_path))
    cfg = compose_env(monkeypatch, ROLLING)["train"]["task_config"]
    cfg.update(source=source, message=message)
    with pytest.raises(lifecycle.KitLogGateError):
        lifecycle.SharedWorker(emit_boot_message, cfg, 2)


def test_file_only_sink_and_concurrent_world_directories(monkeypatch, tmp_path):
    lifecycle = pytest.importorskip("robodojo_runtime.worker_lifecycle")
    monkeypatch.setenv("ROBODOJO_WORLD_LOG_ROOT", str(tmp_path))
    env = compose_env(monkeypatch, ROLLING)
    pids = set()
    with ExitStack() as cleanup:
        for split in ("train", "eval"):
            for index in range(2):
                unrelated_sink = tmp_path / f"{split}-{index}.kit"
                cfg = dict(
                    env[split]["task_config"],
                    file_only=str(unrelated_sink),
                    source="carb.progress.plugin",
                    message="Asset event missing the AssetId event, ignoring",
                )
                worker = lifecycle.SharedWorker(emit_boot_message, cfg, 2)
                cleanup.callback(worker.close, False)
                pids.add(worker.call("step"))
                assert b"[Error]" in unrelated_sink.read_bytes()
    folders = list(tmp_path.glob("world-*"))
    assert len(pids) == len(folders) == 4
    assert all(p.is_dir() and p.stat().st_mode & 0o077 == 0 for p in folders)
    assert all((p / "monitor.json").is_file() for p in folders)


def test_relative_or_absent_directory_is_rejected(monkeypatch, tmp_path):
    gate = pytest.importorskip("robodojo_runtime.world_log_gate")
    monkeypatch.setenv("ROBODOJO_WORLD_LOG_ROOT", "relative")
    cfg = compose_env(monkeypatch, ROLLING)["train"]["task_config"]
    with pytest.raises(ValueError, match="absolute"):
        gate.log_gate_config(cfg)
    with pytest.raises(OSError, match="directory creation failed"):
        gate.WorldLogGate(str(tmp_path / "missing"), retention="rolling")
