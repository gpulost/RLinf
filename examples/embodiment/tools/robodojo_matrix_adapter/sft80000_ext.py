"""RLinf inference-only adapter for the original RoboDojo SFT policy.

The policy wrapper and model source remain external: this adapter never owns or
publishes model weights, private model code, or rollout observations.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch


def _numpy(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def convert_observation(obs):
    """Convert the native RLinf observation without changing the policy contract."""
    head, wrists, states = (_numpy(obs[key]) for key in ("main_images", "wrist_images", "states"))
    if states.ndim != 2 or states.shape[1] != 14 or not np.isfinite(states).all():
        raise ValueError("native states must be finite [B,14]")
    batch = states.shape[0]
    if head.ndim != 4 or head.shape[0] != batch or head.shape[-1] != 3 or head.dtype != np.uint8:
        raise ValueError("head camera must be uint8 [B,H,W,3]")
    if wrists.ndim != 5 or wrists.shape[:2] != (batch, 2) or wrists.shape[-1] != 3 or wrists.dtype != np.uint8:
        raise ValueError("wrist cameras must be uint8 [B,2,H,W,3]")
    instructions = list(obs["task_descriptions"])
    if len(instructions) != batch or any(not isinstance(x, str) or not x for x in instructions):
        raise ValueError("expected a nonempty instruction for every lane")
    return (head, wrists[:, 0], wrists[:, 1]), states, instructions


def _source():
    root = Path(os.environ["SFT80000_MODEL_SOURCE"]).resolve(strict=True)
    expected = os.environ["SFT80000_MODEL_SHA"]
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip()
    if actual != expected or dirty:
        raise RuntimeError(f"model source mismatch or dirty: {actual}, dirty={bool(dirty)}")
    return root


@contextmanager
def _policy_autocast_cache(enabled):
    """Set the caller thread's cache policy without entering a new AMP scope."""
    previous = torch.is_autocast_cache_enabled()
    if enabled is None:
        yield previous
        return
    torch.set_autocast_cache_enabled(enabled)
    try:
        yield torch.is_autocast_cache_enabled()
    finally:
        torch.set_autocast_cache_enabled(previous)


def build_policy(cfg, torch_dtype=None):
    """Register the model already resident in the original inference wrapper."""
    del torch_dtype
    cache_setting = os.environ.get("SFT80000_AUTOCAST_CACHE")
    if cache_setting not in (None, "0", "1"):
        raise ValueError("SFT80000_AUTOCAST_CACHE must be unset, 0 or 1")
    cache_enabled = None if cache_setting is None else cache_setting == "1"
    root = _source()
    wrapper = Path(os.environ["SFT80000_WRAPPER"]).resolve(strict=True)
    digest = hashlib.sha256(wrapper.read_bytes()).hexdigest()
    if digest != os.environ["SFT80000_WRAPPER_SHA256"]:
        raise RuntimeError("policy wrapper SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("robodojo_sft80000_policy", wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The reference wrapper otherwise hard-codes an adjacent source checkout.
    # Override before initialization, and retain its original transformation code.
    if not hasattr(module, "_SOURCE"):
        raise RuntimeError("wrapper must expose its model source root")
    module._SOURCE = root
    policy = module.Policy80000(str(cfg.model_path), device="cuda:0")
    metadata = policy.metadata()
    expected = {"source_commit": os.environ["SFT80000_MODEL_SHA"], "source_dirty": False,
                "action_kind": "absolute", "chunk_size": 50, "state_input": "simulator_native",
                "action_output": "simulator_native", "camera_order": ["head", "left_wrist", "right_wrist"],
                "gripper_scale": "0_to_1"}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"unexpected policy contract: {metadata}")
    native_to_policy = np.array([0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13])
    policy_to_native = np.argsort(native_to_policy)
    if not np.array_equal(getattr(module, "_NATIVE_TO_POLICY", None), native_to_policy) or not np.array_equal(
        getattr(module, "_POLICY_TO_NATIVE", None), policy_to_native
    ):
        raise RuntimeError("wrapper dimension permutation does not match the validated native contract")
    from dexbotic.exp.dm05_qwen35_batch import predict_batch
    batch_size = int(os.environ.get("SFT80000_BATCH_SIZE", "4"))
    if batch_size not in (1, 2, 3, 4):
        raise ValueError("SFT80000_BATCH_SIZE must be 1, 2, 3 or 4")
    model = policy.engine.model
    if not isinstance(model, torch.nn.Module):
        raise TypeError("policy engine model must be a torch.nn.Module")
    if os.environ.get("SFT80000_VELOCITY_GRAPH") == "1":
        configure = getattr(model, "configure_inference_velocity_graph", None)
        if not callable(configure):
            raise RuntimeError("requested velocity Graph is absent from model source")
        configure(True, stage_prefix_once=True)

    class PolicyAdapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.policy = policy
            self.model_metadata = {**metadata, "autocast_cache_override": cache_enabled}

        def predict_action_batch(self, env_obs, **kwargs):
            del kwargs
            from action_provenance import action_fingerprints, batch_fingerprint
            inputs = convert_observation(env_obs)
            start = time.monotonic()
            from PIL import Image
            images, states, instructions = inputs
            results = []
            cache_by_microbatch = []
            for first in range(0, len(states), batch_size):
                requests = []
                for i in range(first, min(first + batch_size, len(states))):
                    policy_state = states[i, native_to_policy].astype(np.float32, copy=False)
                    cameras = [Image.fromarray(camera[i]) for camera in images]
                    requests.append(self.policy.engine.prepare_input(
                        instructions[i], cameras, policy_state, robot_type="dual_arx5"
                    ))
                # No explicit initial_noise: the model samples independent standard
                # Gaussian noise per lane, as in the original serial inference.
                with _policy_autocast_cache(cache_enabled) as active_cache:
                    cache_by_microbatch.append(active_cache)
                    batch = predict_batch(self.policy.engine, requests)
                if len(batch) != len(requests):
                    raise ValueError("batch model returned the wrong number of actions")
                results.extend(_numpy(action)[:, policy_to_native] for action in batch)
            output = np.asarray(results, dtype=np.float32)
            if output.shape != (inputs[1].shape[0], 50, 14) or not np.isfinite(output).all():
                raise ValueError(f"policy returned invalid actions: {output.shape}")
            actions = torch.from_numpy(np.ascontiguousarray(output))
            stats_fn = getattr(self.model, "inference_velocity_graph_stats", None)
            row = {"method": "action", "batch": len(output), "inference_batch_size": batch_size, "seconds": time.monotonic() - start,
                   "actions": action_fingerprints(actions), "action_batch_sha256": batch_fingerprint(actions),
                   "autocast_cache_by_microbatch": cache_by_microbatch,
                   "graph_stats": stats_fn() if callable(stats_fn) else None}
            path = Path(os.environ["MOCK_OUTPUT"]) / f"sft-policy-{os.getpid()}.jsonl"
            with path.open("a") as stream:
                stream.write(json.dumps(row, default=str) + "\n")
            # Actual actions are retained; no synthetic PPO values or logprobs.
            return actions, {"forward_inputs": {"action": actions}}

    policy_seed = os.environ.get("SFT80000_POLICY_SEED")
    if policy_seed is not None:
        import random
        rank = int(os.environ.get("RANK", "-1"))
        base = int(policy_seed)
        if rank < 0 or not 0 <= base + rank < 2**32:
            raise ValueError("policy seed must fit uint32 and require a valid RLinf rank")
        random.seed(base + rank)
        np.random.seed(base + rank)
        torch.manual_seed(base + rank)
        metadata["policy_seed"] = base + rank
        metadata["policy_seed_base"] = base
    return PolicyAdapter()


def register():
    """Called once by the driver and independently inside every Ray worker."""
    from rlinf.models import register_model
    register_model("dm05_robodojo_sft", build_policy, category="embodied", force=True)
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
    if not hasattr(MultiStepRolloutWorker, "sft_resident"):
        def resident(self):
            parameters = {}
            for p in self.hf_model.parameters():
                parameters[str(p.device)] = parameters.get(str(p.device), 0) + p.numel() * p.element_size()
            return {"rank": self._rank, "pid": os.getpid(), "stage_count": self.num_pipeline_stages,
                    "parameter_bytes_by_device": parameters, "allocated": torch.cuda.memory_allocated(),
                    "metadata": self.hf_model.model_metadata}
        MultiStepRolloutWorker.sft_resident = resident
    from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv
    if not getattr(RoboDojoEnv, "_sft_metrics_installed", False):
        original = RoboDojoEnv.chunk_step
        def timed(self, actions):
            from action_provenance import action_fingerprints, batch_fingerprint
            from episode_telemetry import lane_outcomes
            start = time.monotonic()
            result = original(self, actions)
            _, _, terminated, truncated, infos = result
            info = infos[-1]
            mask = info.get("executed_mask")
            if mask is None:
                raise RuntimeError("missing actual executed action mask")
            if not hasattr(self, "_sft_episode_indices"):
                self._sft_episode_indices = [0] * int(actions.shape[0])
            lanes = lane_outcomes(terminated, truncated, info, self._sft_episode_indices, require_complete=True)
            if self.task_name == "general_pickup" and any(
                lane.get("layout_id") is None or lane.get("sim_seed") is None for lane in lanes
            ):
                raise ValueError("general_pickup requires runtime layout_id and sim_seed for every lane")
            row = {"pid": os.getpid(), "requested_lanes": int(actions.shape[0]), "horizon": int(actions.shape[1]),
                   "executed": int(mask.sum().item()), "executed_per_lane": mask.sum(dim=1).tolist(),
                   "seconds": time.monotonic() - start,
                   "lanes": lanes,
                   "actions": action_fingerprints(actions), "action_batch_sha256": batch_fingerprint(actions)}
            with (Path(os.environ["MOCK_OUTPUT"]) / f"chunk-{os.getpid()}.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            return result
        RoboDojoEnv.chunk_step = timed
        RoboDojoEnv._sft_metrics_installed = True
    from rlinf.workers.env.env_worker import EnvWorker, get_env_attr
    if not getattr(EnvWorker, "_sft_stagger_installed", False):
        original_setup = EnvWorker._setup_env_and_wrappers
        original_init = EnvWorker.init_worker
        def gated_setup(self, *args, **kwargs):
            parallel = os.environ.get("SFT80000_PARALLEL_INIT") == "1"
            if parallel or os.environ.get("SFT80000_STAGGER_INIT") == "1":
                from staggered_init import grant_wait_timeout, mark_rank_event, wait_for_grant
                output = os.environ["MOCK_OUTPUT"]
                rank_timeout = int(os.environ.get("SFT80000_RANK_INIT_TIMEOUT_S", "3600"))
                if parallel:
                    mark_rank_event(output, self._rank, "waiting")
                wait_for_grant(output, self._rank, parallel=parallel,
                               timeout_s=grant_wait_timeout(rank_timeout, rank_count=1 if parallel else 8))
                if parallel:
                    mark_rank_event(output, self._rank, "started")
            wrappers = original_setup(self, *args, **kwargs)
            if parallel:
                mark_rank_event(output, self._rank, "constructed")
            return wrappers

        def gated_init(self):
            if os.environ.get("SFT80000_PARALLEL_INIT") == "1":
                from staggered_init import mark_rank_event
                output = os.environ["MOCK_OUTPUT"]
                try:
                    result = original_init(self)
                except BaseException as exc:
                    mark_rank_event(output, self._rank, "failed", error_type=type(exc).__name__)
                    raise
                mark_rank_event(output, self._rank, "ready")
                return result
            result = original_init(self)
            if os.environ.get("SFT80000_STAGGER_INIT") == "1":
                from staggered_init import mark_rank_ready
                mark_rank_ready(os.environ["MOCK_OUTPUT"], self._rank)
            return result
        EnvWorker._setup_env_and_wrappers = gated_setup
        EnvWorker.init_worker = gated_init
        EnvWorker._sft_stagger_installed = True
    def close(self):
        for env in self.env_list:
            closer = get_env_attr(env, "close")
            if closer is not None:
                closer()
        return True
    def topology(self):
        stages = []
        for env in self.env_list:
            world_topology = get_env_attr(env, "world_topology")
            if world_topology is None:
                raise RuntimeError("missing RoboDojo world_topology")
            stages.append(world_topology())
        return {"rank": self._rank, "stage_count": len(self.env_list), "stages": stages}
    EnvWorker.sft_close = close
    EnvWorker.sft_topology = topology
