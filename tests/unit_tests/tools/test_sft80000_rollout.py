"""CPU checks of the SFT policy boundary and no-PPO rollout settings."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3] / "examples/embodiment/tools/robodojo_matrix_adapter"
sys.path.insert(0, str(ROOT))
from sft80000_ext import build_policy, convert_observation
from sft80000_config import configure


def observation():
    return {"main_images": torch.full((2, 2, 3, 3), 10, dtype=torch.uint8),
            "wrist_images": torch.stack([torch.full((2, 2, 3, 3), 20, dtype=torch.uint8),
                                          torch.full((2, 2, 3, 3), 30, dtype=torch.uint8)], dim=1),
            "states": torch.arange(28, dtype=torch.float32).reshape(2, 14),
            "task_descriptions": ["a", "b"]}


def test_native_contract_and_validation():
    obs = observation()
    images, states, instructions = convert_observation(obs)
    assert [int(view[0, 0, 0, 0]) for view in images] == [10, 20, 30]
    np.testing.assert_array_equal(states, obs["states"].numpy())
    assert instructions == ["a", "b"]
    obs["wrist_images"] = obs["wrist_images"][:, :1]
    with pytest.raises(ValueError):
        convert_observation(obs)


@pytest.mark.parametrize("setting,prior", [(None, False), ("0", True), ("1", False)])
def test_real_policy_boundary_preserves_actions_and_graph_setting(monkeypatch, tmp_path, setting, prior):
    import sft80000_ext
    monkeypatch.setattr(sft80000_ext, "_source", lambda: tmp_path)
    monkeypatch.setenv("SFT80000_MODEL_SHA", "fixed")
    monkeypatch.setenv("SFT80000_VELOCITY_GRAPH", "1")
    monkeypatch.setenv("SFT80000_BATCH_SIZE", "2")
    monkeypatch.setenv("SFT80000_POLICY_SEED", "1000")
    monkeypatch.setenv("RANK", "3")
    if setting is None:
        monkeypatch.delenv("SFT80000_AUTOCAST_CACHE", raising=False)
    else:
        monkeypatch.setenv("SFT80000_AUTOCAST_CACHE", setting)
    effective = prior if setting is None else setting == "1"
    fail_forward = False
    batch_calls = []
    batch_module = ModuleType("dexbotic.exp.dm05_qwen35_batch")
    def predict_batch(engine, requests):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.is_autocast_cache_enabled() is effective
            if fail_forward:
                raise RuntimeError("forward failed")
        batch_calls.append(len(requests))
        return [np.broadcast_to(request["state"], (50, 14)).copy() for request in requests]
    batch_module.predict_batch = predict_batch
    monkeypatch.setitem(sys.modules, "dexbotic", ModuleType("dexbotic"))
    monkeypatch.setitem(sys.modules, "dexbotic.exp", ModuleType("dexbotic.exp"))
    monkeypatch.setitem(sys.modules, "dexbotic.exp.dm05_qwen35_batch", batch_module)
    monkeypatch.setenv("MOCK_OUTPUT", str(tmp_path))
    wrapper = tmp_path / "policy.py"
    wrapper.write_text('''import numpy as np\nimport torch\n_SOURCE = None\n_NATIVE_TO_POLICY = np.array([0,1,2,3,4,5,12,6,7,8,9,10,11,13])\n_POLICY_TO_NATIVE = np.argsort(_NATIVE_TO_POLICY)\nclass Model(torch.nn.Module):\n def __init__(self):\n  super().__init__(); self.p=torch.nn.Parameter(torch.ones(1)); self.configured=False\n def configure_inference_velocity_graph(self, enabled, stage_prefix_once):\n  self.configured=enabled and stage_prefix_once\n def inference_velocity_graph_stats(self): return {"replays": 1}\nclass Policy80000:\n def __init__(self, checkpoint_path, device):\n  self.engine=type("Engine",(),{"model": Model(),"prepare_input":lambda self, instruction, cameras, state, robot_type: {"state":state}})()\n def metadata(self):\n  return {"source_commit":"fixed","source_dirty":False,"action_kind":"absolute","chunk_size":50,"state_input":"simulator_native","action_output":"simulator_native","camera_order":["head","left_wrist","right_wrist"],"gripper_scale":"0_to_1"}\n def predict(self, images, states, instructions):\n  assert [x[0,0,0,0] for x in images]==[10,20,30]\n  return np.broadcast_to(states[:,None,:],(2,50,14)).copy()\n''')
    monkeypatch.setenv("SFT80000_WRAPPER", str(wrapper))
    monkeypatch.setenv("SFT80000_WRAPPER_SHA256", hashlib.sha256(wrapper.read_bytes()).hexdigest())
    policy = build_policy(SimpleNamespace(model_path=str(tmp_path)))
    with torch.autocast("cpu", enabled=False, cache_enabled=prior):
        actions, metadata = policy.predict_action_batch(observation())
        assert torch.is_autocast_cache_enabled() is prior
        fail_forward = True
        with pytest.raises(RuntimeError, match="forward failed"):
            policy.predict_action_batch(observation())
        assert torch.is_autocast_cache_enabled() is prior
    np.testing.assert_array_equal(actions[:, 0, :].numpy(), observation()["states"].numpy())
    assert torch.equal(metadata["forward_inputs"]["action"], actions)
    assert "prev_values" not in metadata and "prev_logprobs" not in metadata
    assert policy.model.configured
    assert policy.model_metadata["policy_seed"] == 1003
    expected = torch.rand(4, generator=torch.Generator().manual_seed(1003))
    assert torch.equal(torch.rand(4), expected)
    assert batch_calls == [2]
    ledger, = tmp_path.glob("sft-policy-*.jsonl")
    assert json.loads(ledger.read_text())["autocast_cache_by_microbatch"] == [effective]
    assert policy.model_metadata["autocast_cache_override"] is (None if setting is None else effective)


def test_invalid_cache_option_fails_before_model_load(monkeypatch):
    monkeypatch.setenv("SFT80000_AUTOCAST_CACHE", "false")
    with pytest.raises(ValueError, match="SFT80000_AUTOCAST_CACHE"):
        build_policy(SimpleNamespace())


def test_config_uses_native_and_does_not_collect_ppo_data(tmp_path):
    cfg = OmegaConf.create({"actor":{"model":{"refresh8":{}}},
       "rollout":{"model":{"refresh8":{}},"pipeline_stage_num":1},
       "runner":{"logger":{}}, "env": {"train": {"task_config":{"max_episode_steps":700},
       "max_episode_steps":700, "video_cfg":{}, "w1_gripper_width_m":0.08},
       "eval":{"video_cfg":{}}}})
    out = configure(cfg, "/tmp/ckpt", tmp_path, "/tmp/assets")
    assert out.env.train.state_action_order == "native"
    assert "w1_gripper_width_m" not in out.env.train
    assert out.env.train.total_num_envs == 256
    assert out.env.train.task_config.shared_world_lanes_per_world == 16
    assert out.env.train.max_steps_per_rollout_epoch == 2400
    assert out.actor.model.num_action_chunks == 50
    assert out.rollout.pipeline_stage_num == 1
    assert out.rollout.collect_prev_infos is False
    assert out.rollout.collect_final_values is False
    assert out.rollout.enable_offload is False
    eight = configure(out, "/tmp/ckpt", tmp_path, "/tmp/assets", lanes_per_world=8, reset_concurrency=1)
    assert eight.env.train.task_config.shared_world_reset_concurrency == 1
    assert eight.env.train.total_num_envs == 128
    assert eight.env.train.task_config.shared_world_lanes_per_world == 8
    out.cluster = {"component_placement": {"actor": "0-7", "env,rollout": "0-7"}}
    smoke = configure(out, "/tmp/ckpt", tmp_path, "/tmp/assets", smoke=True)
    assert smoke.env.train.total_num_envs == 2
    assert smoke.env.train.task_config.shared_world_lanes_per_world == 2
    assert smoke.env.train.max_steps_per_rollout_epoch == 100
    assert smoke.cluster.component_placement.actor == "0"
    assert smoke.cluster.component_placement["env,rollout"] == "0"
    four = configure(out, "/tmp/ckpt", tmp_path, "/tmp/assets", smoke=True, smoke_lanes=4, smoke_decisions=5)
    assert four.env.train.max_steps_per_rollout_epoch == 250
    assert four.env.train.total_num_envs == 4
    assert four.env.train.task_config.shared_world_lanes_per_world == 4
    full_probe = configure(out, "/tmp/ckpt", tmp_path, "/tmp/assets", smoke=True,
                           smoke_lanes=16, smoke_worlds=2, smoke_decisions=5, reset_concurrency=1)
    assert full_probe.env.train.total_num_envs == 32
    assert full_probe.env.train.task_config.shared_world_reset_concurrency == 1
    assert full_probe.env.train.task_config.shared_world_lanes_per_world == 16


def test_general_pickup_horizon_and_layout_rng_are_explicit(tmp_path):
    cfg = OmegaConf.create({"actor":{"model":{"refresh8":{}}},
       "rollout":{"model":{"refresh8":{}},"pipeline_stage_num":1},
       "runner":{"logger":{}}, "env": {"train": {"task_config":{"max_episode_steps":700},
       "max_episode_steps":700, "video_cfg":{}}, "eval":{"video_cfg":{}}}})
    with pytest.raises(ValueError, match="RNG seed"):
        configure(cfg, "/tmp/ckpt", tmp_path, "/tmp/assets", task_name="general_pickup")
    cfg = configure(cfg, "/tmp/ckpt", tmp_path, "/tmp/assets", task_name="general_pickup", layout_rng_seed=9123)
    assert cfg.env.train.task_config.task_name == "general_pickup"
    assert cfg.env.train.task_config.random is True
    assert cfg.env.train.task_config.layout_rng_seed == 9123
    assert cfg.env.train.task_config.max_episode_steps == cfg.env.train.max_episode_steps == 200
    assert cfg.env.train.max_steps_per_rollout_epoch == 2400


def test_layout_seed_offset_is_per_global_lane():
    from rlinf.envs.sim.robodojo.robodojo_env import task_config_for_instance
    cfg = OmegaConf.create({"layout_rng_seed": 9123, "layout_rng_lane_offset": 7})
    assert task_config_for_instance(cfg, seed_offset=3, num_envs=32)["layout_rng_lane_offset"] == 103
    assert task_config_for_instance(cfg, seed_offset=6, num_envs=16)["layout_rng_lane_offset"] == 103
    assert cfg.layout_rng_lane_offset == 7
    assert "layout_rng_lane_offset" not in task_config_for_instance(OmegaConf.create({}), 1, 16)
    with pytest.raises(ValueError):
        task_config_for_instance(OmegaConf.create({"layout_rng_seed": -1}), 0, 16)


def test_layout_inventory_is_receipt_checked_and_uses_runtime_order(tmp_path):
    import json
    from general_pickup_workload import describe_workload
    root = tmp_path / "assets"
    layout_dir = root / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
    layout_dir.mkdir(parents=True)
    for suffix in (2, 10):
        (layout_dir / f"general_pickup_{suffix}.json").write_text("{}")
    payload = root / "Assets/object.usd"
    payload.write_bytes(b"asset")
    layouts = [str(x.relative_to(root)) for x in layout_dir.glob("*.json")]
    (root / "discovery.json").write_text(json.dumps({"revision":"abc", "layouts":layouts,
       "files":[{"path":"Assets/object.usd", "size":5}]}))
    (root / "download-verification.json").write_text(json.dumps({"revision":"abc", "files":1,
       "layouts":2, "sha_or_git_blob_verified":True}))
    result = describe_workload(root, layout_seed=10, policy_seed=20, output=tmp_path / "workload.json")
    assert [x["path"].split("_")[-1] for x in result["inventory"]] == ["2.json", "10.json"]
    assert [x["runtime_layout_id"] for x in result["inventory"]] == [0, 1]
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset size changed"):
        describe_workload(root, layout_seed=10, policy_seed=20, output=tmp_path / "invalid.json")


def test_terminal_layout_comes_from_pre_reset_info():
    from episode_telemetry import lane_outcomes
    result = lane_outcomes(torch.tensor([[False,True], [False,False]]),
                           torch.zeros((2,2), dtype=torch.bool),
                           {"_final_info":torch.tensor([True,False]),
                            "final_info":{"layout_id":torch.tensor([3,9]),
                                          "sim_seed":torch.tensor([101,102]),
                                          "episode":{"episode_len":torch.tensor([142,30]),
                                                     "success_once":torch.tensor([True,False]),
                                                     "return":torch.tensor([1.,0.])}}},
                           [0,0], require_complete=True)
    assert result[0]["layout_id"] == 3 and result[0]["sim_seed"] == 101
    assert result[0]["episode_len"] == 142 and result[0]["success_once"] is True


def test_general_pickup_native_horizon_must_be_reported():
    from general_pickup_workload import validate_native_worlds
    topology = [{"stages": [[{"pid": 123, "lanes": 16, "task_name": "general_pickup", "native_step_limit": 200}]]}]
    validate_native_worlds(topology)
    topology[0]["stages"][0][0]["native_step_limit"] = 700
    with pytest.raises(ValueError, match="native world contract"):
        validate_native_worlds(topology)


def test_general_pickup_short_terminal_prefix_preserves_episode_and_seed():
    """Exercise actual RLinf chunk/reset bookkeeping with a 142-step success."""
    from types import MethodType
    import rlinf.envs.sim.robodojo.robodojo_env as mod
    from episode_telemetry import lane_outcomes
    env = mod.RoboDojoEnv.__new__(mod.RoboDojoEnv)
    env.num_envs=1; env.center_crop=False; env._state_perm=None; env._action_perm=None
    env.w1_gripper_width_m=None; env._elapsed_steps=torch.zeros(1,dtype=torch.long)
    env.prev_step_reward=torch.zeros(1); env._done=torch.zeros(1,dtype=torch.bool)
    env._session_ids=None; env.ignore_terminations=False; env.use_custom_reward=False
    env.use_rel_reward=False; env.record_metrics=True; env.auto_reset=True
    env.cfg=SimpleNamespace(max_episode_steps=200,video_cfg=SimpleNamespace(save_video=False),
                            get=lambda name,default=None:default)
    env._init_metrics()
    image=np.zeros((2,2,3),dtype=np.uint8)
    raw=[{"state":np.zeros(14,dtype=np.float32),"full_image":image,"instruction":"pick up"}]
    prefix=iter([50,50,42]); submitted=[]
    def step(actions):
        submitted.append(actions.copy()); n=next(prefix); done=n==42
        return raw,[float(done)],[done],[False],[{"success":done,"executed_steps":n,"layout_id":5,"sim_seed":123}]
    env.venv = SimpleNamespace(step=step)
    reset_calls=[]
    def reset(self,env_idx=None,env_seeds=None):
        reset_calls.append(list(env_idx)); self._reset_metrics(env_idx)
        return self._extract_obs_image(raw),{}
    env.reset=MethodType(reset,env)
    episodes=[0]
    for _ in range(3):
        _,_,term,trunc,infos=env.chunk_step(torch.ones((1,50,14)))
        result=lane_outcomes(term,trunc,infos[-1],episodes,require_complete=True)
    assert len(submitted)==3 and all(x.shape==(1,50,14) for x in submitted)
    assert infos[-1]["executed_mask"].sum().item()==42
    assert result[0]["episode_len"]==142 and result[0]["success_once"] is True
    assert result[0]["layout_id"]==5 and result[0]["sim_seed"]==123
    assert reset_calls==[[0]] and int(env.elapsed_steps[0])==0 and episodes==[1]


def test_cgroup_guard_checks_observed_usage_and_preserves_event(tmp_path):
    from staggered_init import CgroupGuard
    cg=tmp_path/"cg";cg.mkdir()
    (cg/"memory.max").write_text("1000\n"); (cg/"memory.current").write_text("500\n")
    (cg/"memory.stat").write_text("anon 400\nfile 100\ninactive_file 30\n")
    (cg/"memory.events").write_text("oom 0\noom_kill 0\n")
    guard=CgroupGuard(tmp_path/"measure.jsonl",root=cg,limit_ratio=.95)
    assert guard.sample("ready")["current_bytes"]==500
    (cg/"memory.current").write_text("960\n")
    with pytest.raises(MemoryError,match="actual cgroup usage"):
        guard.sample("pressure",1)
    import json
    rows=[json.loads(s) for s in (tmp_path/"measure.jsonl").read_text().splitlines()]
    assert rows[-1]["rank"]==1 and rows[-1]["current_bytes"]==960


def test_staggered_initialization_grants_one_rank_at_a_time(tmp_path):
    import threading, time
    from staggered_init import CgroupGuard, run_staggered_init
    cg=tmp_path/"cg";cg.mkdir()
    (cg/"memory.max").write_text("1000\n"); (cg/"memory.current").write_text("500\n")
    (cg/"memory.stat").write_text("anon 400\n"); (cg/"memory.events").write_text("oom 0\n")
    guard=CgroupGuard(tmp_path/"measure.jsonl",root=cg)
    class Handle:
        def done(self): return False
        def wait(self): return None
    def fake_workers():
        gates=tmp_path/"init-gates"
        while not (gates/"grant-0").exists(): time.sleep(.01)
        assert not (gates/"grant-1").exists()
        (gates/"ready-0").write_text("ok")
        while not (gates/"grant-1").exists(): time.sleep(.01)
        (gates/"ready-1").write_text("ok")
    worker=threading.Thread(target=fake_workers);worker.start()
    run_staggered_init(tmp_path,Handle(),2,guard,rank_timeout_s=15)
    worker.join()
    assert (tmp_path/"init-gates/ready-1").exists()


def test_grant_wait_budget_covers_all_prior_rank_deadlines():
    from staggered_init import grant_wait_timeout
    assert grant_wait_timeout(3600) == 8 * 3600 + 300
    assert grant_wait_timeout(15, rank_count=2) == 330
    with pytest.raises(ValueError):
        grant_wait_timeout(0)
