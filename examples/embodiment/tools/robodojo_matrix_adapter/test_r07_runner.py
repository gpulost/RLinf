import importlib.util
import builtins
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
import torch

import r07_coordinator
import r07_initialization
import r07_runner


class FakeVectorEnv:
    instances = []

    def __init__(self, config, n_envs, env_seeds):
        self.world = config["layout_rng_lane_offset"] // 8
        self.reset_calls = []
        self.steps = 0
        self.closed = False
        self.instances.append(self)

    def world_topology(self):
        return [{"pid": 123, "lanes": 8}]

    def reset(self, env_idx=None, env_seeds=None):
        self.reset_calls.append(env_idx)

    def get_obs(self):
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        return [{"full_image": image, "left_wrist_image": image,
                 "right_wrist_image": image, "state": np.zeros(14),
                 "instruction": "Pick up the target."} for _ in range(8)]

    def step(self, actions):
        assert actions.shape == (8, 50, 14)
        self.steps += 1
        term = np.zeros(8, dtype=bool)
        if self.steps == 1:
            term[3] = True
        info = [{"executed_steps": 17 if term[i] else 50,
                 "layout_id": i, "sim_seed": 100 + i} for i in range(8)]
        return self.get_obs(), np.zeros(8), term, np.zeros(8, dtype=bool), info

    def close(self, clear_cache=False):
        self.closed = True


class RunnerTest(unittest.TestCase):
    def setUp(self):
        FakeVectorEnv.instances.clear()

    def test_world_launch_deadlines(self):
        self.assertEqual(r07_initialization.world_launch_deadline(100, 0, "staggered_world"), 100)
        self.assertEqual(r07_initialization.world_launch_deadline(100, 15, "staggered_world"), 212.5)
        self.assertEqual(r07_initialization.world_launch_deadline(100, 15, "parallel_rank"), 100)
        with self.assertRaises(ValueError):
            r07_initialization.world_launch_deadline(100, 0, "invalid")

    def test_coordinator_passes_mode_and_records_schedule(self):
        class FinishedProcess:
            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

        for mode, interval in (("staggered_world", 7.5), ("parallel_rank", 0)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "output"
                command = ["r07_coordinator.py", "--config", "config.yaml", "--output", str(output)]
                if mode == "parallel_rank":
                    command += ["--world-init-mode", mode]
                with (mock.patch.object(sys, "argv", command),
                      mock.patch.object(r07_coordinator.time, "monotonic", return_value=100),
                      mock.patch.object(r07_coordinator.subprocess, "Popen", return_value=FinishedProcess()) as popen):
                    r07_coordinator.main()
                schedule = json.loads((output / "schedule.json").read_text())
                self.assertEqual(schedule["world_init_mode"], mode)
                self.assertEqual(schedule["interval_seconds"], interval)
                self.assertEqual(schedule["world_launch_deadlines"],
                                 [190 + interval * world for world in range(16)])
                self.assertEqual(schedule["wait_for_local_first_world_ready"], mode == "parallel_rank")
                self.assertEqual(popen.call_count, 8)
                for call in popen.call_args_list:
                    args = call.args[0]
                    self.assertEqual(args[args.index("--world-init-mode") + 1], mode)

    def test_both_entry_points_reject_invalid_mode(self):
        for script in ("r07_coordinator.py", "r07_runner.py"):
            args = [sys.executable, str(Path(__file__).with_name(script)),
                    "--config", "config.yaml", "--output", "output", "--world-init-mode", "invalid"]
            if script == "r07_runner.py":
                args += ["--rank", "0", "--start-time", "0"]
            result = subprocess.run(args, text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid choice", result.stderr)

    def test_parallel_rank_waits_for_first_world_and_can_cancel(self):
        ready = threading.Event()
        stopped = threading.Event()
        requests = queue.Queue()
        package = types.ModuleType("robodojo_runtime")
        bridge = types.ModuleType("robodojo_runtime.bridge")
        bridge.VectorEnv = FakeVectorEnv
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                sys.modules, {"robodojo_runtime": package, "robodojo_runtime.bridge": bridge}):
            output = Path(directory)
            thread = threading.Thread(target=r07_runner.world_loop, args=(
                0, 1, time.monotonic() - 1, {}, output, requests, stopped, threading.Lock(),
                "parallel_rank", ready))
            thread.start()
            self.assertFalse((output / "world-08.jsonl").exists())
            stopped.set()
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            self.assertFalse((output / "world-08.jsonl").exists())

            stopped.clear()
            thread = threading.Thread(target=r07_runner.world_loop, args=(
                0, 1, time.monotonic() - 1, {}, output, requests, stopped, threading.Lock(),
                "parallel_rank", ready))
            thread.start()
            ready.set()
            world, _, _, future = requests.get(timeout=3)
            self.assertEqual(world, 8)
            self.assertEqual(json.loads((output / "world-08.jsonl").read_text().splitlines()[0])
                             ["world_init_mode"], "parallel_rank")
            stopped.set()
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())

    def test_close_failure_is_reported_to_rank(self):
        class FailingCloseEnv(FakeVectorEnv):
            def close(self, clear_cache=False):
                raise RuntimeError("close failed")

        package = types.ModuleType("robodojo_runtime")
        bridge = types.ModuleType("robodojo_runtime.bridge")
        bridge.VectorEnv = FailingCloseEnv
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                sys.modules, {"robodojo_runtime": package, "robodojo_runtime.bridge": bridge}):
            output = Path(directory)
            requests = queue.Queue()
            stopped = threading.Event()
            thread = threading.Thread(target=r07_runner.world_loop, args=(
                0, 0, time.monotonic() - 1, {}, output, requests, stopped, threading.Lock()))
            thread.start()
            for _ in range(48):
                _, _, _, future = requests.get(timeout=3)
                future.set_result(np.zeros((8, 50, 14), dtype=np.float32))
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            world, _, _, error = requests.get(timeout=3)
            self.assertEqual(world, 0)
            self.assertIsInstance(error, RuntimeError)
            self.assertTrue(stopped.is_set())
            self.assertEqual(json.loads((output / "world-00.jsonl").read_text().splitlines()[-1])
                             ["phase"], "close")

    def test_parallel_rank_first_world_advances_during_peer_initialization(self):
        peer_reset_started = threading.Event()
        release_peer = threading.Event()

        class SlowPeerEnv(FakeVectorEnv):
            def reset(self, env_idx=None, env_seeds=None):
                if self.world == 1 and env_idx is None:
                    peer_reset_started.set()
                    if not release_peer.wait(timeout=5):
                        raise TimeoutError("peer reset was not released")
                super().reset(env_idx=env_idx, env_seeds=env_seeds)

        package = types.ModuleType("robodojo_runtime")
        bridge = types.ModuleType("robodojo_runtime.bridge")
        bridge.VectorEnv = SlowPeerEnv
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                sys.modules, {"robodojo_runtime": package, "robodojo_runtime.bridge": bridge}):
            output = Path(directory)
            requests = queue.Queue()
            stopped = threading.Event()
            first_world_ready = threading.Event()
            lock = threading.Lock()
            threads = [threading.Thread(target=r07_runner.world_loop, args=(
                0, world, time.monotonic() - 1, {}, output, requests, stopped, lock,
                "parallel_rank", first_world_ready)) for world in (0, 1)]
            try:
                for thread in threads:
                    thread.start()
                self.assertTrue(peer_reset_started.wait(timeout=3))
                for decision in range(3):
                    world, index, _, future = requests.get(timeout=3)
                    self.assertEqual((world, index), (0, decision))
                    future.set_result(np.zeros((8, 50, 14), dtype=np.float32))
                first_records = [json.loads(line) for line in (output / "world-00.jsonl").read_text().splitlines()]
                peer_records = [json.loads(line) for line in (output / "world-08.jsonl").read_text().splitlines()]
                first_ready_time = next(r["time_monotonic"] for r in first_records if r["event"] == "ready")
                self.assertLessEqual(first_ready_time, peer_records[0]["actual_monotonic"])
            finally:
                stopped.set()
                release_peer.set()
                for thread in threads:
                    thread.join(timeout=3)
                self.assertFalse(any(thread.is_alive() for thread in threads))

    def test_failed_first_world_cancels_waiting_peer(self):
        class FailingResetEnv(FakeVectorEnv):
            def reset(self, env_idx=None, env_seeds=None):
                raise RuntimeError("first World reset failed")

        package = types.ModuleType("robodojo_runtime")
        bridge = types.ModuleType("robodojo_runtime.bridge")
        bridge.VectorEnv = FailingResetEnv
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                sys.modules, {"robodojo_runtime": package, "robodojo_runtime.bridge": bridge}):
            output = Path(directory)
            requests = queue.Queue()
            stopped = threading.Event()
            first_world_ready = threading.Event()
            lock = threading.Lock()
            threads = [threading.Thread(target=r07_runner.world_loop, args=(
                0, world, time.monotonic() - 1, {}, output, requests, stopped, lock,
                "parallel_rank", first_world_ready)) for world in (1, 0)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
            self.assertTrue(stopped.is_set())
            self.assertIsInstance(requests.get(timeout=1)[-1], RuntimeError)
            self.assertFalse((output / "world-08.jsonl").exists())

    def test_rank_main_fails_when_world_close_fails(self):
        class FailingCloseEnv(FakeVectorEnv):
            def close(self, clear_cache=False):
                raise RuntimeError("close failed")

        class FakePolicy:
            model_metadata = {}

            def predict_action_batch(self, observation):
                return torch.zeros((8, 50, 14)), None

        package = types.ModuleType("robodojo_runtime")
        bridge = types.ModuleType("robodojo_runtime.bridge")
        bridge.VectorEnv = FailingCloseEnv
        policy_module = types.ModuleType("sft80000_ext")
        policy_module.build_policy = lambda config: FakePolicy()
        modules = {"robodojo_runtime": package, "robodojo_runtime.bridge": bridge,
                   "sft80000_ext": policy_module}
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, modules), \
                mock.patch.dict("os.environ", {"MATRIX_RUNTIME_ROOT": directory,
                                               "MATRIX_RLINF_ROOT": directory,
                                               "SFT80000_CHECKPOINT": "checkpoint"}), \
                mock.patch.object(sys, "path", list(sys.path)):
            config = Path(directory) / "config.yaml"
            config.write_text("env:\n  train:\n    task_config: {}\n")
            args = types.SimpleNamespace(rank=0, output=directory, config=str(config),
                                         start_time=time.monotonic() - 120,
                                         world_init_mode="staggered_world")
            with self.assertRaisesRegex(RuntimeError, "world.*failed"):
                r07_runner.rank_main(args)

    def test_first_world_import_failure_releases_waiting_peer(self):
        package = types.ModuleType("robodojo_runtime")
        bridge = types.ModuleType("robodojo_runtime.bridge")
        bridge.VectorEnv = FakeVectorEnv
        original_import = builtins.__import__

        def fail_first_world(name, *args, **kwargs):
            if name == "robodojo_runtime.bridge" and threading.current_thread().name == "world-zero":
                raise ImportError("runtime import failed")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                sys.modules, {"robodojo_runtime": package, "robodojo_runtime.bridge": bridge}), \
                mock.patch("builtins.__import__", side_effect=fail_first_world):
            output = Path(directory)
            requests = queue.Queue()
            stopped = threading.Event()
            ready = threading.Event()
            lock = threading.Lock()
            threads = [threading.Thread(name=name, target=r07_runner.world_loop, args=(
                0, world, time.monotonic() - 1, {}, output, requests, stopped, lock,
                "parallel_rank", ready)) for world, name in ((1, "world-one"), (0, "world-zero"))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
            self.assertTrue(stopped.is_set())
            self.assertIsInstance(requests.get(timeout=1)[-1], ImportError)
            self.assertFalse((output / "world-08.jsonl").exists())

    def test_policy_failure_stops_and_joins_world_threads(self):
        started = [threading.Event(), threading.Event()]
        exited = [threading.Event(), threading.Event()]

        def fake_world_loop(rank, world, start_time, config, output, requests, stopped,
                            cold_capture_lock, mode, ready):
            started[world].set()
            stopped.wait(timeout=3)
            exited[world].set()

        def fail_policy(config):
            self.assertTrue(all(event.wait(timeout=3) for event in started))
            raise RuntimeError("policy load failed")

        policy_module = types.ModuleType("sft80000_ext")
        policy_module.build_policy = fail_policy
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                sys.modules, {"sft80000_ext": policy_module}), \
                mock.patch.dict("os.environ", {"MATRIX_RUNTIME_ROOT": directory,
                                               "MATRIX_RLINF_ROOT": directory,
                                               "SFT80000_CHECKPOINT": "checkpoint"}), \
                mock.patch.object(sys, "path", list(sys.path)), \
                mock.patch.object(r07_runner, "world_loop", side_effect=fake_world_loop):
            config = Path(directory) / "config.yaml"
            config.write_text("env:\n  train:\n    task_config: {}\n")
            args = types.SimpleNamespace(rank=0, output=directory, config=str(config),
                                         start_time=time.monotonic(),
                                         world_init_mode="parallel_rank")
            with self.assertRaisesRegex(RuntimeError, "policy load failed"):
                r07_runner.rank_main(args)
            self.assertTrue(all(event.is_set() for event in exited))

    def test_rank_main_fails_on_runtime_import_error(self):
        original_import = builtins.__import__

        def fail_runtime(name, *args, **kwargs):
            if name == "robodojo_runtime.bridge":
                raise ImportError("runtime import failed")
            return original_import(name, *args, **kwargs)

        policy_module = types.ModuleType("sft80000_ext")
        policy_module.build_policy = lambda config: types.SimpleNamespace(model_metadata={})
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
                sys.modules, {"sft80000_ext": policy_module}), \
                mock.patch.dict("os.environ", {"MATRIX_RUNTIME_ROOT": directory,
                                               "MATRIX_RLINF_ROOT": directory,
                                               "SFT80000_CHECKPOINT": "checkpoint"}), \
                mock.patch.object(sys, "path", list(sys.path)), \
                mock.patch("builtins.__import__", side_effect=fail_runtime):
            config = Path(directory) / "config.yaml"
            config.write_text("env:\n  train:\n    task_config: {}\n")
            args = types.SimpleNamespace(rank=0, output=directory, config=str(config),
                                         start_time=time.monotonic(),
                                         world_init_mode="parallel_rank")
            with self.assertRaisesRegex(RuntimeError, "world.*failed"):
                r07_runner.rank_main(args)

    def test_worlds_advance_independently_and_partial_reset(self):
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
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                requests = queue.Queue()
                stopped = threading.Event()
                cold_capture_lock = threading.Lock()
                start = time.monotonic() - 100
                threads = [threading.Thread(target=module.world_loop, args=(
                    0, world, start, {}, output, requests, stopped, cold_capture_lock)) for world in range(2)]
                for thread in threads:
                    thread.start()
                blocked = None
                completed = 0
                while completed < 48:
                    world_id, decision, obs, future = requests.get(timeout=10)
                    self.assertNotIsInstance(future, BaseException)
                    self.assertEqual(obs["states"].shape, (8, 14))
                    if world_id == 0:
                        blocked = future
                    else:
                        future.set_result(np.zeros((8, 50, 14), dtype=np.float32))
                        completed += 1
                self.assertTrue(threads[0].is_alive())
                self.assertIsNotNone(blocked)
                stopped.set()
                for thread in threads:
                    thread.join(timeout=4)
                self.assertFalse(any(thread.is_alive() for thread in threads))
                records = [json.loads(line) for line in (output / "world-08.jsonl").read_text().splitlines()]
                self.assertEqual(sum(record["event"] == "decision" for record in records), 48)
                self.assertEqual(records[2]["completed"][0]["lane"], 3)
                self.assertEqual(records[2]["executed_steps"][3], 17)
                self.assertEqual(records[2]["lane_infos"][0]["layout_id"], 0)
                self.assertEqual(records[2]["lane_infos"][0]["sim_seed"], 100)
                env = next(env for env in FakeVectorEnv.instances if env.world == 1)
                self.assertEqual(env.reset_calls, [None, [3]])
                self.assertTrue(env.closed)
        finally:
            for name, value in previous.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


if __name__ == "__main__":
    unittest.main()
