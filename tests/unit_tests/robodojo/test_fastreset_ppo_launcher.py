"""Resolve a private Hydra asset group through the standard PPO shell launcher."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


def test_train_and_eval_load_explicit_assets_from_private_group(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("aiohttp")
    checkout = Path(__file__).resolve().parents[3]
    entry = tmp_path / "examples/embodiment"
    entry.mkdir(parents=True)
    for name in ("run_embodiment.sh", "sim_env.sh", "train_embodied_agent.py", "config"):
        (entry / name).symlink_to(checkout / "examples/embodiment" / name)
    group = tmp_path / "private/assets"
    group.mkdir(parents=True)
    options = {
        "mdl_export_overrides": {"Assets/Material/example.mdl": "SelectedExport"},
        "rigid_mass_profiles": {
            "Assets/Object/example/object.usdz": {
                "source": "/worker/official source/object.usdz",
                "receipt": "/worker/private/receipt.json",
            }
        },
    }
    (group / "approved.yaml").write_text(yaml.safe_dump(options))
    manifest = tmp_path / "replay.json"
    manifest.write_text('{"insert_key":{"success_seeds":[0,1]}}')
    result = subprocess.run(
        [
            "bash", str(entry / "run_embodiment.sh"),
            "robodojo_put_bottles_into_dustbin_ppo_openpi_pi05", "ALOHA",
            "+env@env.train=robodojo_shared_world_fastreset",
            "+env@env.eval=robodojo_shared_world_fastreset",
            "+robodojo_task=insert_key",
            "+assets@env.train.task_config=approved",
            "+assets@env.eval.task_config=approved",
            "env.eval.task_config.random=false",
            f"env.eval.seeds_path={manifest}",
            "runner.val_check_interval=1",
            "--config-dir", str(group.parent), "--cfg", "job", "--resolve", "--package", "env",
        ],
        env={
            **os.environ,
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            "PYTHONPATH": f"{checkout}:{os.environ.get('PYTHONPATH', '')}",
        },
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert result.returncode == 0, result.stdout
    _, marker, payload = result.stdout.partition("# @package env\n")
    assert marker, result.stdout
    cfg = yaml.safe_load(payload)
    for split in ("train", "eval"):
        task = cfg[split]["task_config"]
        assert task["task_name"] == "insert_key"
        assert task["shared_world_reset_mode"] == "reset_dr_fast"
        assert task["random"] == (split == "train")
        assert cfg[split]["seeds_path"] == (None if split == "train" else str(manifest))
        for key, expected in options.items():
            assert task[key] == expected
