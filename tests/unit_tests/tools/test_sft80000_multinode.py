"""CPU contracts for the opt-in experimental two-node SFT rollout path."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import pytest
from omegaconf import OmegaConf

ROOT=Path(__file__).resolve().parents[3]/'examples/embodiment/tools/robodojo_matrix_adapter'
sys.path.insert(0,str(ROOT))
import multinode_support as support
from matrix_contract import validate_topology
from sft80000_config import configure


def fixture():
    residents=[];topology=[];reports=[]
    for node in range(2):
        gpus=[{'uuid':f'GPU-{node}-{i}'} for i in range(4)]
        reports.append({'rank':node,'gpus':gpus})
        for i,gpu in enumerate(gpus):
            rank=node*4+i;pid=10+3*i;w0,w1=pid+1,pid+2;uuid=gpu['uuid']
            residents.append({'rank':rank,'pid':pid,'node_rank':node,'gpu_uuids':[uuid],'stage_count':1})
            topology.append({'rank':rank,'node_rank':node,'stage_count':1,
                             'stages':[[{'pid':w0,'lanes':16},{'pid':w1,'lanes':16}]],
                             'local_gpu_by_pid':{str(w0):[uuid],str(w1):[uuid]}})
    return residents,topology,reports


def test_pid_is_node_local_and_gpus_match_current_reports():
    residents,topology,reports=fixture()
    validate_topology(topology,2,16,multinode=True)
    assert len(support.validate_gpu_bindings(residents,topology))==8
    support.validate_report_gpus(residents,reports)
    topology[1]['stages'][0][0]['pid']=topology[0]['stages'][0][0]['pid']
    with pytest.raises(ValueError,match='unique within a node'):
        validate_topology(topology,2,16,multinode=True)


def test_mismatched_node_gpu_and_reports_are_rejected():
    residents,topology,reports=fixture()
    topology[0]['local_gpu_by_pid'][str(topology[0]['stages'][0][0]['pid'])]=['GPU-1-0']
    with pytest.raises(RuntimeError,match='GPU binding'):
        support.validate_gpu_bindings(residents,topology)
    residents,_,reports=fixture();reports[1]['gpus'][0]['uuid']='GPU-UNKNOWN'
    with pytest.raises(RuntimeError,match='do not match'):
        support.validate_report_gpus(residents,reports)


def test_process_names_are_node_qualified_only_in_opt_in_mode(monkeypatch):
    monkeypatch.delenv('SFT80000_MULTINODE',raising=False)
    assert support.process_tag(42)=='42'
    monkeypatch.setenv('SFT80000_MULTINODE','1')
    monkeypatch.setenv('CLUSTER_NODE_RANK','1')
    assert support.process_tag(42)=='node-1-pid-42'
    monkeypatch.delenv('CLUSTER_NODE_RANK')
    with pytest.raises(RuntimeError,match='CLUSTER_NODE_RANK'):support.process_tag(42)


def test_two_node_config_preserves_rollout_and_rejects_smoke(tmp_path):
    cfg=OmegaConf.create({'cluster':{'num_nodes':1,'component_placement':{'actor':'0-7','env,rollout':'0-7'}},
      'actor':{'model':{'refresh8':{}}},'rollout':{'model':{'refresh8':{}},'pipeline_stage_num':1},
      'runner':{'logger':{}},'env':{'train':{'task_config':{'max_episode_steps':700},'max_episode_steps':700,
      'video_cfg':{}},'eval':{'video_cfg':{}}}})
    out=configure(cfg,'/tmp/ckpt',tmp_path,'/tmp/assets',multinode=True,
                  task_name='general_pickup',layout_rng_seed=123,lanes_per_world=16,reset_concurrency=1)
    assert out.cluster.num_nodes==2 and out.env.train.total_num_envs==256
    assert out.env.train.task_config.shared_world_lanes_per_world==16
    assert out.env.train.max_steps_per_rollout_epoch==2400 and out.actor.model.num_action_chunks==50
    with pytest.raises(ValueError,match='multi-node mode requires'):
        configure(cfg,'/tmp/ckpt',tmp_path,'/tmp/assets',multinode=True,smoke=True,
                  task_name='general_pickup',layout_rng_seed=123)


@pytest.mark.parametrize('node_count', [2, 8])
def test_guard_samples_node_pinned_actors_and_fails_closed(monkeypatch,tmp_path,node_count):
    monkeypatch.setenv('SFT80000_NODE_COUNT', str(node_count))
    gpus_per_node = 8 // node_count
    import staggered_init
    calls=[]
    class Guard:
        def __init__(self,file,limit_ratio):self.file=file
        def sample(self,phase,rank):calls.append((self.file,phase,rank));return {'current_bytes':1}
    monkeypatch.setattr(staggered_init,'CgroupGuard',Guard)
    monkeypatch.setattr(support.subprocess,'check_output',lambda *a,**k:
                        '\n'.join(f'GPU-{i}, 20, 96000' for i in range(gpus_per_node)))
    class Method:
        def __init__(self,func):self.remote=func
    class Actor:
        def __init__(self,obj):self.sample=Method(obj.sample)
    class RemoteClass:
        def __init__(self,cls):self.cls=cls
        def options(self,*,scheduling_strategy):
            calls.append(('pinned',scheduling_strategy.node_id));return self
        def remote(self,*args):return Actor(self.cls(*args))
    ray=ModuleType('ray')
    ray.nodes=lambda:[{'Alive':True, 'NodeID':f'node-{i}', 'Resources':{'GPU':gpus_per_node}}
                      for i in range(node_count)]
    ray.remote=lambda **kw:lambda cls:RemoteClass(cls)
    ray.get=lambda values,timeout=None:values
    util=ModuleType('ray.util');strategies=ModuleType('ray.util.scheduling_strategies')
    strategies.NodeAffinitySchedulingStrategy=lambda node_id,soft:SimpleNamespace(node_id=node_id,soft=soft)
    monkeypatch.setitem(sys.modules,'ray',ray);monkeypatch.setitem(sys.modules,'ray.util',util)
    monkeypatch.setitem(sys.modules,'ray.util.scheduling_strategies',strategies)
    if node_count == 8:
        monitor = ModuleType('host_memory')
        monitor.read_host_memory = lambda **params: {'available_bytes': 120*2**30}
        monkeypatch.setitem(sys.modules, 'host_memory', monitor)
        monkeypatch.setenv('SFT80000_EXPECTED_HOST_GIB','1914')
    guards=support.RayNodeGuards(tmp_path,limit_ratio=0.95)
    assert all(('pinned', f'node-{i}') in calls for i in range(node_count))
    assert len(guards.sample('rollout',7))==node_count
    assert len(list(tmp_path.glob('gpu-node-*.jsonl')))==node_count
    if node_count == 8:
        assert len(list(tmp_path.glob('host-node-*.jsonl'))) == 8
        def pressure(**params):
            raise RuntimeError('physical pressure')
        monitor.read_host_memory = pressure
        with pytest.raises(RuntimeError, match='physical pressure'):
            guards.sample('rollout')
    ray.nodes=lambda:[{'Alive':True,'NodeID':'only','Resources':{'GPU':4}}]
    with pytest.raises(RuntimeError,match='live Ray nodes'):
        support.RayNodeGuards(tmp_path)


def test_check_each_native_world_before_rollout():
    _, topology, _ = fixture()
    for rank in topology:
        for world in rank['stages'][0]:
            world.update(capture_extra_reads=7, prestart_candidate=False, candidate_state_only=True,
                         malloc_arena_max='2')
    support.validate_world_settings(topology)
    for key, bad in [('capture_extra_reads', 0), ('prestart_candidate', True),
                     ('candidate_state_only', False), ('malloc_arena_max', None)]:
        world = topology[-1]['stages'][0][-1]
        old, world[key] = world[key], bad
        with pytest.raises(RuntimeError, match='rank 7'):
            support.validate_world_settings(topology)
        world[key] = old

def test_eight_nodes_have_independent_pid_namespaces_and_one_gpu_each(monkeypatch):
    monkeypatch.setenv('SFT80000_NODE_COUNT', '8')
    residents, topology, _ = fixture()
    reports = []
    for rank, (policy, env) in enumerate(zip(residents, topology)):
        policy['node_rank'] = env['node_rank'] = rank
        policy['pid'] = 100
        gpu = policy['gpu_uuids'][0]
        for offset, world in enumerate(env['stages'][0], 101):
            world['pid'] = offset
        env['local_gpu_by_pid'] = {'101': [gpu], '102': [gpu]}
        reports.append({'rank': rank, 'gpus': [{'uuid': gpu}]})
    validate_topology(topology, 2, 16, multinode=True)
    assert len(support.validate_gpu_bindings(residents, topology)) == 8
    support.validate_report_gpus(residents, reports)
    topology[7]['node_rank'] = 6
    with pytest.raises(ValueError):
        validate_topology(topology, 2, 16, multinode=True)
    monkeypatch.setenv('SFT80000_NODE_COUNT', '3')
    with pytest.raises(ValueError, match='2 or 8'):
        support.node_count()
