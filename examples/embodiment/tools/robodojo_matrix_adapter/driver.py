import os,time,json,threading,datetime,traceback,subprocess
from pathlib import Path
import ray
from omegaconf import OmegaConf,open_dict
from mock_ext import register
from output_isolation import isolate_outputs
from matrix_contract import configure_workload, parse_gpu_map, validate_import_source, validate_topology, SCHEMA
register()
import rlinf,robodojo_runtime
imports={'rlinf':rlinf.__file__,'robodojo_runtime':robodojo_runtime.__file__}
for name,root_env in (('rlinf','MATRIX_RLINF_ROOT'),('robodojo_runtime','MATRIX_RUNTIME_ROOT')):
 validate_import_source(name,imports[name],os.environ[root_env])
(Path(os.environ['MOCK_OUTPUT'])/'imports.json').write_text(json.dumps(imports,indent=2))
from rlinf.config import validate_cfg
from rlinf.scheduler import Cluster,Channel
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
p=Path(os.environ['MOCK_OUTPUT']);cfg=OmegaConf.load('/dexmal-jingxinghui-data/operations/robodojo-shared-world-20261201/candidate-config-shared-v18.yaml')
with open_dict(cfg):
 reset_concurrency=int(os.environ['MATRIX_RESET_CONCURRENCY']) if os.environ.get('MATRIX_RESET_CONCURRENCY') else None
 configure_workload(cfg,int(os.environ['MATRIX_WORLDS']),int(os.environ['MATRIX_LANES']),reset_concurrency)
 if cfg.env.train.total_num_envs != int(os.environ['MATRIX_TOTAL_ENVS']):raise ValueError('total environment count disagrees with matrix case')
 cfg=isolate_outputs(cfg,p)
 if os.environ.get('PAIR_ARM') not in ('real','mock','graph'):raise ValueError('PAIR_ARM must be real, mock or graph')
 if os.environ['PAIR_ARM']=='graph':
  cfg.rollout.model.inference_optimizations={'enabled':True,'native_decode_graph':True,'delimiter_ids_cache':True,'blocked_index_reuse':True}
  if cfg.rollout.model.refresh8.native_decode_cuda_graph or not cfg.rollout.model.refresh8.cot_token_ppo:raise ValueError('Graph arm requires sampled CoT and refresh8 graph disabled')
 cfg.env.train.task_config.random=False
 cfg.env.train.seeds_path=os.environ['PAIR_SEEDS_PATH']
 cfg.env.train.use_fixed_reset_state_ids=True
 for kind in ('actor','rollout'):
  cfg[kind].model.refresh8.record_dir=''
  cfg[kind].model.refresh8.phase_trace_dir=''
 pair_arm = os.environ.get("PAIR_ARM")
 if os.environ.get("CLOSED_LOOP_POLICY") == "1":
  if pair_arm != "graph":raise ValueError("closed-loop requires graph policy")
  cfg.env.train.task_config.random = True
  cfg.env.train.seeds_path = None
  cfg.env.train.use_fixed_reset_state_ids = False
  if cfg.env.train.max_steps_per_rollout_epoch != 2400 or cfg.env.train.rollout_epoch != 1 or cfg.actor.model.num_action_chunks != 50:raise ValueError("unexpected rollout schedule")

cfg=validate_cfg(cfg);(p/'resolved-config.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
start=time.monotonic();cluster=Cluster(cluster_cfg=cfg.cluster,distributed_log_dir=cfg.runner.per_worker_log_path);place=HybridComponentPlacement(cfg,cluster)
roll=MultiStepRolloutWorker.create_group(cfg).launch(cluster,name=cfg.rollout.group_name,placement_strategy=place.get_strategy('rollout'))
env=EnvWorker.create_group(cfg).launch(cluster,name=cfg.env.group_name,placement_strategy=place.get_strategy('env'))
actor_chan=Channel.create('MockActor');env_chan=Channel.create('Env');roll_chan=Channel.create('Rollout');counts={};sink_errors=[];stop=threading.Event()
def drain():
 while not stop.is_set():
  try:
   item=actor_chan.get();k=type(item).__name__;counts[k]=counts.get(k,0)+1
  except Exception as e:
   sink_errors.append(type(e).__name__);print('SINK_ERROR',type(e).__name__,str(e),flush=True);break
threading.Thread(target=drain,daemon=True).start();init=time.monotonic()
try:
 r=roll.init_worker();e=env.init_worker();r.wait();e.wait();start_resident=roll.matrix_resident().wait();topology=env.matrix_topology().wait();validate_topology(topology,int(os.environ['MATRIX_WORLDS']),int(os.environ['MATRIX_LANES']));(p/'topology.json').write_text(json.dumps({'schema':SCHEMA,'ranks':topology},indent=2));ready=time.monotonic();print('MOCK_READY_SECONDS',ready-init,flush=True)
 env.set_global_step(0).wait();roll.set_global_step(0).wait();run=time.monotonic()
 eh=env.interact(input_channel=env_chan,rollout_channel=roll_chan,reward_channel=None);rh=roll.generate(input_channel=roll_chan,output_channel=env_chan,actor_channel=actor_chan)
 env_results=eh.wait();rh.wait();end=time.monotonic()
 if os.environ.get('CLOSED_LOOP_POLICY')=='1':
  deadline=time.monotonic()+60
  while time.monotonic()<deadline and not sink_errors and (counts.get('PolicyPart',0)<384 or counts.get('EnvPart',0)<384):time.sleep(.05)
  if sink_errors or counts.get('PolicyPart',0)!=384 or counts.get('EnvPart',0)!=384:raise RuntimeError(f'trajectory sink incomplete: {counts} errors={sink_errors}')
 end_resident=roll.matrix_resident().wait();end_topology=env.matrix_topology().wait();validate_topology(end_topology,int(os.environ['MATRIX_WORLDS']),int(os.environ['MATRIX_LANES']));
 if end_topology!=topology:raise RuntimeError('world topology changed during rollout')
 print('MOCK_ROLLOUT_SECONDS',end-run,'TOTAL_SINCE_DRIVER',end-start,'SINK_COUNTS',counts,flush=True)
 def gpu_map():
  data=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=10)
  (p/'gpu-compute-processes.csv').write_text(data)
  return parse_gpu_map(data)
 gpu_by_pid=gpu_map();starts={x['rank']:x for x in start_resident};ranks=[]
 for item in end_resident:
  before=starts[item['rank']];uuids=gpu_by_pid.get(item['pid'],set());uuid=next(iter(uuids)) if len(uuids)==1 else None
  if item['stage_count']!=1 or before['stage_count']!=1 or not uuid or before['pid']!=item['pid'] or before['cuda_parameter_bytes']!=item['cuda_parameter_bytes'] or item['non_cuda_parameter_bytes'] or before['non_cuda_parameter_bytes']:
   raise RuntimeError(f'residency changed or missing: {before} {item} uuid={uuid}')
  ranks.append(dict(item,gpu_uuid=uuid,verified_start=True,verified_end=True,start=before))
 if len(ranks)!=8 or len({x['gpu_uuid'] for x in ranks})!=8:raise RuntimeError('expected exactly one policy on each of eight GPUs')
 rank_gpu={x['rank']:x['gpu_uuid'] for x in ranks}
 for entry in topology:
  for world in entry['stages'][0]:
   if gpu_by_pid.get(world['pid'],set()) != {rank_gpu[entry['rank']]}:raise RuntimeError(f'world GPU does not match policy rank: {entry} {gpu_by_pid.get(world["pid"])}')
 pair_arm = os.environ['PAIR_ARM']
 if pair_arm is not None:
  for item in ranks:
   provenance_file=p/f"pair-provenance-{item['pid']}.json"
   provenance=json.loads(provenance_file.read_text())
   if provenance.get('pid')!=item['pid'] or provenance.get('pair_arm')!=pair_arm or provenance.get('group')!='RolloutGroup':
    raise RuntimeError(f"rank {item['rank']} has invalid runtime provenance")
 if pair_arm == "graph":
  for item in ranks:
   policy_log=p/f"pair-policy-{item['pid']}.jsonl";import_log=p/f"graph-import-{item['pid']}.json"
   rows=[json.loads(line) for line in policy_log.read_text().splitlines()]
   stats=[row['graph_after'] for row in rows if row['graph_after'] is not None]
   if not import_log.is_file() or not stats or stats[-1].get('replays',0)<=0:raise RuntimeError(f"rank {item['rank']} did not use sampled native Graph")
 (p/'resident.json').write_text(json.dumps({'ranks':ranks},indent=2))
 records=[json.loads(line) for path in p.glob('chunk-*.jsonl') for line in path.read_text().splitlines()]
 expected=8*48
 if len(records)!=expected or any(x['executed'] is None or x['horizon']!=50 or x['requested_lanes']!=int(os.environ['MATRIX_LANES'])*int(os.environ['MATRIX_WORLDS']) for x in records):
  raise RuntimeError(f'chunk instrumentation mismatch: {len(records)} vs {expected}')
 if os.environ.get('CLOSED_LOOP_POLICY')=='1':
  from action_provenance import verify_action_transport
  policy_rows=[json.loads(line) for path in p.glob('pair-policy-*.jsonl') for line in path.read_text().splitlines()]
  proof=verify_action_transport(policy_rows,records,expected_lanes=12288)
  (p/'action-transport.json').write_text(json.dumps(proof,indent=2))
 executed=sum(x['executed'] for x in records);resets=sum(x['terminated']+x['truncated'] for x in records)
 (p/'result.json').write_text(json.dumps({'schema':SCHEMA,'pair_arm':pair_arm,'closed_loop_policy':os.environ.get('CLOSED_LOOP_POLICY')=='1','reset_concurrency':reset_concurrency,'initialization_seconds':ready-init,'rollout_seconds':end-run,'executed_steps':executed,'resets':resets,'chunk_batches':len(records),'total_seconds':end-start,'sink_counts':counts,'env_result_ranks':len(env_results)},indent=2))
except BaseException:
 traceback.print_exc();raise
finally:
 try:env.close_mock().wait()
 except BaseException as x:print('CLOSE_ERROR',type(x).__name__,str(x),flush=True)
 stop.set();ray.shutdown()
