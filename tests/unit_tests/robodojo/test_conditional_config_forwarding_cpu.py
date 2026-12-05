"""Exercise the real adapter methods without importing Ray, Torch or Isaac."""
import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "rlinf/envs/sim/robodojo/robodojo_env.py"


def adapter_methods(captured):
    """Compile unchanged function bodies from the checkout under test."""
    tree = ast.parse(SOURCE.read_text())
    config_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "task_config_for_instance")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RoboDojoEnv")
    init_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_init_env")
    module = ast.fix_missing_locations(ast.Module(body=[config_fn, init_fn], type_ignores=[]))
    def remote(config, n_envs, seeds, env):
        captured.update(config=config, n_envs=n_envs, seeds=seeds, env=env)
        return object()
    namespace = {"os": os, "Path": Path, "OmegaConf": OmegaConf,
                 "_RemoteVectorEnv": remote, "_create_curobo_configs": lambda _: None,
                 "_validate_managed_asset_profiles": lambda *_: None}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["_init_env"]


class ForwardingTest(unittest.TestCase):
    def run_adapter(self, cache):
        yaml = """\
assets_path: null
task_config:
  task_name: fold_clothes_random
  shared_world: true
  shared_world_reset_mode: reset_dr_fast
  mdl_export_overrides:
    'Assets/Material/a/example.mdl': example
  rigid_mass_profiles:
    'Assets/Object/example/object.usdz':
      source: ${oc.env:TEST_OFFICIAL_ASSET}
      receipt: ${oc.env:TEST_MASS_RECEIPT}
"""
        captured = {}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "TEST_OFFICIAL_ASSET": "/worker/official/object.usdz",
            "TEST_MASS_RECEIPT": "/worker/receipt.json",
        }, clear=True):
            if cache is not None:
                os.environ["ROBODOJO_ISAAC_MDL_CACHE"] = cache
            Path(tmp, "case.yaml").write_text(yaml)
            with initialize_config_dir(config_dir=tmp, version_base=None):
                cfg = compose(config_name="case")
            fake = SimpleNamespace(cfg=cfg, seed_offset=0, num_envs=2,
                                   worker_info=object(), reset_state_ids=SimpleNamespace(tolist=lambda: [0, 1]))
            adapter_methods(captured)(fake)
        self.assertEqual(captured["config"]["mdl_export_overrides"], {"Assets/Material/a/example.mdl": "example"})
        self.assertEqual(captured["config"]["rigid_mass_profiles"]["Assets/Object/example/object.usdz"],
                         {"source": "/worker/official/object.usdz", "receipt": "/worker/receipt.json"})
        return captured["env"]

    def test_cache_is_forwarded_when_set(self):
        self.assertEqual(self.run_adapter("/worker/mdl-cache")["ROBODOJO_ISAAC_MDL_CACHE"], "/worker/mdl-cache")

    def test_unset_cache_is_not_overridden(self):
        self.assertNotIn("ROBODOJO_ISAAC_MDL_CACHE", self.run_adapter(None))


if __name__ == "__main__":
    unittest.main()
