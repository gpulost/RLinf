"""Opt-in helpers for node-local evidence; not a multi-node admission guarantee."""
import os
import subprocess
from collections import Counter
import json
from pathlib import Path


def enabled():
    return os.environ.get('SFT80000_MULTINODE') == '1'


def node_count():
    value = os.environ.get("SFT80000_NODE_COUNT", "2")
    if value not in ("2", "8"):
        raise ValueError("SFT80000_NODE_COUNT must be 2 or 8")
    return int(value)


def report_paths():
    return [Path(os.environ[f"SFT80000_NODE{rank}_REPORT"]) for rank in range(node_count())]


def node_rank():
    raw=os.environ.get('CLUSTER_NODE_RANK')
    if raw not in {str(rank) for rank in range(node_count())}:
        raise RuntimeError('CLUSTER_NODE_RANK is outside the configured cluster')
    return int(raw)


def process_tag(pid=None):
    pid=os.getpid() if pid is None else pid
    return f'node-{node_rank()}-pid-{pid}' if enabled() else str(pid)


def local_gpu_map():
    from matrix_contract import parse_gpu_map
    out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid',
                                 '--format=csv,noheader,nounits'],text=True,timeout=10)
    return parse_gpu_map(out)


def validate_gpu_bindings(residents, topology):
    if len(residents)!=8 or len(topology)!=8:
        raise RuntimeError('expected eight policy and environment ranks')
    policies={x['rank']:x for x in residents};envs={x['rank']:x for x in topology}
    if set(policies)!=set(range(8)) or set(envs)!=set(range(8)):
        raise RuntimeError('rank identities are missing or duplicated')
    per_node=Counter();seen_gpus=set();seen_processes=set();rank_gpu={}
    for rank in range(8):
        p,e=policies[rank],envs[rank];node=p.get('node_rank')
        if type(node) is not int or node not in range(node_count()) or e.get('node_rank')!=node:
            raise RuntimeError('policy and environment are on different nodes')
        gpu_set=p.get('gpu_uuids') or []
        if len(gpu_set)!=1 or gpu_set[0] in seen_gpus:
            raise RuntimeError('each policy must occupy one distinct GPU')
        gpu=gpu_set[0];seen_gpus.add(gpu);rank_gpu[rank]=gpu;per_node[node]+=1
        if p.get('stage_count')!=1 or e.get('stage_count')!=1 or len(e.get('stages',[]))!=1 or len(e['stages'][0])!=2:
            raise RuntimeError('wrong stage or world count')
        processes=[p.get('pid')]
        mapping=e.get('local_gpu_by_pid') or {}
        for world in e['stages'][0]:
            pid=world.get('pid');processes.append(pid)
            if world.get('lanes')!=16 or mapping.get(str(pid))!=[gpu]:
                raise RuntimeError('world lane count or node-local GPU binding mismatch')
        for pid in processes:
            if type(pid) is not int or pid<=0 or (node,pid) in seen_processes:
                raise RuntimeError('invalid or repeated node-local process identity')
            seen_processes.add((node,pid))
    if per_node != {rank: 8 // node_count() for rank in range(node_count())}:
        raise RuntimeError('rank counts differ from configured node topology')
    return rank_gpu


def validate_world_settings(topology):
    for rank in topology:
        for world in rank['stages'][0]:
            if (world.get('capture_extra_reads') != 7
                    or world.get('prestart_candidate') is not False
                    or world.get('candidate_state_only') is not True
                    or world.get('malloc_arena_max') != '2'):
                raise RuntimeError(f"unexpected camera, candidate, or allocator setting on rank {rank['rank']}: {world}")


def validate_report_gpus(residents, reports):
    expected = {report['rank']: {gpu['uuid'] for gpu in report['gpus']} for report in reports}
    if len(reports) != node_count() or set(expected) != set(range(node_count())):
        raise RuntimeError('preflight node ranks are invalid')
    actual = {rank: set() for rank in expected}
    for resident in residents:
        node = resident.get('node_rank')
        gpu = resident.get('gpu_uuids') or []
        if node not in actual or len(gpu) != 1:
            raise RuntimeError('missing policy node-local GPU observation')
        actual[node].add(gpu[0])
    if actual != expected:
        raise RuntimeError('Ray GPU assignments do not match current node preflight')


class RayNodeGuards:
    """Pin a guard to each Ray node and surface failed samples to the driver."""
    def __init__(self, output, *, limit_ratio=0.95):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        from staggered_init import CgroupGuard
        nodes=[n for n in ray.nodes() if n.get('Alive') and n.get('Resources',{}).get('GPU',0)>0]
        gpus_per_node = 8 // node_count()
        if len(nodes) != node_count() or any(n['Resources'].get('GPU') != gpus_per_node for n in nodes):
            raise RuntimeError('live Ray nodes do not match the configured GPU topology')
        @ray.remote(num_cpus=0)
        class GuardActor:
            def __init__(self, file, ratio):
                self.guard=CgroupGuard(file,limit_ratio=ratio)
                self.gpu_file=Path(file).with_name(Path(file).name.replace('cgroup-','gpu-'))
            def sample(self, phase, rank):
                import csv, io, json, time
                row=self.guard.sample(phase,rank)
                if os.environ.get('SFT80000_EXPECTED_HOST_GIB'):
                    from host_memory import read_host_memory
                    stats = read_host_memory(expected_total_gib=int(os.environ['SFT80000_EXPECTED_HOST_GIB']),
                                             minimum_available_gib=96,
                                             maximum_full_avg10=5, maximum_some_avg10=20)
                    row['physical_host_memory'] = stats
                    host_log = self.gpu_file.with_name(self.gpu_file.name.replace('gpu-','host-'))
                    with host_log.open('a') as stream:
                        stream.write(json.dumps(dict(phase=phase,rank=rank,memory=stats))+'\n')
                output=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,memory.total',
                                                '--format=csv,noheader,nounits'],text=True,timeout=10)
                gpu=[[x.strip() for x in values] for values in csv.reader(io.StringIO(output)) if values]
                if len(gpu) != gpus_per_node or any(len(x)!=3 for x in gpu):
                    raise RuntimeError('node GPU sampling failed or inventory changed')
                with self.gpu_file.open('a') as stream:
                    stream.write(json.dumps({'monotonic_ns':time.monotonic_ns(),'phase':phase,'rank':rank,'gpus':gpu})+'\n')
                return row
        self._actors=[]
        for node in nodes:
            ident=node['NodeID']
            file=str(Path(output)/f'cgroup-node-{ident}.jsonl')
            self._actors.append(GuardActor.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=ident,soft=False)).remote(file,limit_ratio))
        self._ray=ray
    def sample(self,phase,rank=None):
        return self._ray.get([actor.sample.remote(phase,rank) for actor in self._actors], timeout=30)
