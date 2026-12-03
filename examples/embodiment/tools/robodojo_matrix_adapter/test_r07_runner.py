import importlib.util
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
import types
import unittest

import numpy as np


class FakeVectorEnv:
    instances = []

    def __init__(self, config, n_envs, env_seeds):
        self.lanes = n_envs
        self.world = config["layout_rng_lane_offset"] // n_envs
        self.seeds = env_seeds
        self.offset = config["layout_rng_lane_offset"]
        self.reset_calls = []
        self.steps = 0
        self.closed = False
        self.instances.append(self)

    def world_topology(self):
        return [{"pid": 123, "lanes": self.lanes}]

    def reset(self, env_idx=None, env_seeds=None):
        self.reset_calls.append(env_idx)

    def get_obs(self):
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        return [{"full_image": image, "left_wrist_image": image,
                 "right_wrist_image": image, "state": np.zeros(14),
                 "instruction": "Pick up the target."} for _ in range(self.lanes)]

    def step(self, actions):
        assert actions.shape == (self.lanes, 50, 14)
        self.steps += 1
        term = np.zeros(self.lanes, dtype=bool)
        if self.steps == 1:
            term[self.lanes - 1] = True
        info = [{"executed_steps": 17 if term[i] else 50,
                 "layout_id": i, "sim_seed": 100 + i} for i in range(self.lanes)]
        return self.get_obs(), np.zeros(self.lanes), term, np.zeros(self.lanes, dtype=bool), info

    def close(self, clear_cache=False):
        self.closed = True


class RunnerTest(unittest.TestCase):
    def test_worlds_advance_independently_and_partial_reset(self):
        for lanes in (8, 16):
            with self.subTest(lanes=lanes):
                self.check_worlds_advance_independently_and_partial_reset(lanes)

    def check_worlds_advance_independently_and_partial_reset(self, lanes):
        path = Path(__file__).with_name("r07_runner.py")
        spec = importlib.util.spec_from_file_location("r07_runner", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        package = types.ModuleType("robodojo_runtime")
        bridge = types.ModuleType("robodojo_runtime.bridge")
        bridge.VectorEnv = FakeVectorEnv
        previous = {name: sys.modules.get(name) for name in
                    ("robodojo_runtime", "robodojo_runtime.bridge")}
        sys.modules.update({"robodojo_runtime": package, "robodojo_runtime.bridge": bridge})
        try:
            FakeVectorEnv.instances = []
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                requests = queue.Queue()
                stopped = threading.Event()
                cold_capture_lock = threading.Lock()
                start = time.monotonic() - 100
                threads = [threading.Thread(target=module.world_loop, args=(
                    0, world, start, {"shared_world_lanes_per_world": lanes}, output,
                    requests, stopped, cold_capture_lock)) for world in range(2)]
                for thread in threads:
                    thread.start()
                blocked = None
                completed = 0
                while completed < 48:
                    world_id, decision, obs, future = requests.get(timeout=10)
                    self.assertNotIsInstance(future, BaseException)
                    self.assertEqual(obs["states"].shape, (lanes, 14))
                    if world_id == 0:
                        blocked = future
                    else:
                        future.set_result(np.zeros((lanes, 50, 14), dtype=np.float32))
                        completed += 1
                self.assertTrue(threads[0].is_alive())
                self.assertIsNotNone(blocked)
                stopped.set()
                for thread in threads:
                    thread.join(timeout=4)
                self.assertFalse(any(thread.is_alive() for thread in threads))
                records = [json.loads(line) for line in (output / "world-08.jsonl").read_text().splitlines()]
                self.assertEqual(sum(record["event"] == "decision" for record in records), 48)
                self.assertEqual(records[2]["completed"][0]["lane"], lanes - 1)
                self.assertEqual(records[2]["executed_steps"][lanes - 1], 17)
                self.assertEqual(records[2]["lane_infos"][0]["layout_id"], 0)
                self.assertEqual(records[2]["lane_infos"][0]["sim_seed"], 100)
                env = next(env for env in FakeVectorEnv.instances if env.world == 1)
                self.assertEqual(env.reset_calls, [None, [lanes - 1]])
                self.assertEqual(env.offset, lanes)
                self.assertEqual(env.seeds, list(range(lanes)))
                self.assertTrue(env.closed)
        finally:
            for name, value in previous.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

    def test_lane_configuration_requires_matching_global_environment_count(self):
        path = Path(__file__).with_name("r07_runner.py")
        spec = importlib.util.spec_from_file_location("r07_runner", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for lanes in (8, 16):
            cfg = {"env": {"train": {"total_num_envs": 16 * lanes,
                                      "task_config": {"shared_world_lanes_per_world": lanes}}}}
            self.assertEqual(module.lanes_per_world(cfg), lanes)
            cfg["env"]["train"]["total_num_envs"] -= 1
            with self.assertRaises(ValueError):
                module.lanes_per_world(cfg)
        for invalid in (0, -1, True, "16"):
            cfg = {"env": {"train": {"total_num_envs": 256,
                                      "task_config": {"shared_world_lanes_per_world": invalid}}}}
            with self.assertRaises(ValueError):
                module.lanes_per_world(cfg)


if __name__ == "__main__":
    unittest.main()
