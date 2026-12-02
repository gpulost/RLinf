"""Check completed mock/real arms, without equating timing with causality."""
import json
import statistics
from pathlib import Path
import sys


def read(p): return json.loads(p.read_text())


def validate(root, baseline=None, candidate=None):
    arms={'mock':Path(baseline) if baseline else root/'mock', 'real':Path(candidate) if candidate else root/'real'}
    results={name:read(path/'result.json') for name,path in arms.items()}
    ranks={name:{x['rank']:x['pid'] for x in read(path/'resident.json')['ranks']} for name,path in arms.items()}
    gpus={name:{x['rank']:x['gpu_uuid'] for x in read(path/'resident.json')['ranks']} for name,path in arms.items()}
    if gpus['mock']!=gpus['real']: raise ValueError('GPU assignment differs')
    for field in ('chunk_batches','executed_steps','resets'):
        if results['mock'][field] != results['real'][field]: raise ValueError('workload differs: '+field)
    def chunks(path):
        result={}
        for file in path.glob('chunk-*.jsonl'):
            for line in file.read_text().splitlines():
                row=json.loads(line);result.setdefault(row['seed_offset'], []).append((row['executed'],row['terminated'],row['truncated']))
        return result
    if chunks(arms['mock']) != chunks(arms['real']):raise ValueError('per-worker episode or executed counts differ')
    hashes={}
    times={}
    for name,path in arms.items():
        hashes[name]={};times[name]=[]
        for rank,pid in ranks[name].items():
            rows=[json.loads(s) for s in (path/f'pair-policy-{pid}.jsonl').read_text().splitlines()]
            hashes[name][rank]=[(r['method'],r['batch'],r['input_hash']) for r in rows]
            times[name].extend(r['seconds'] for r in rows)
    if hashes['mock']!=hashes['real']:
        raise ValueError('policy observation hashes differ; not a matched pair')
    return {'input_hashes_match':True,'same_rank_gpu':True,'mock_seconds':results['mock']['rollout_seconds'],'real_seconds':results['real']['rollout_seconds'],'predict_seconds':{name:{'sum':sum(v),'p50':statistics.median(v),'calls':len(v)} for name,v in times.items()},'predict_time_scope':'host wall with CUDA synchronize before/after each action/value call; includes instrumentation and actual DM05 inference only in real arm'}


if __name__=='__main__':
    if len(sys.argv)==3: result=validate(Path('.'),sys.argv[1],sys.argv[2])
    else: result=validate(Path(sys.argv[1]))
    print(json.dumps(result,indent=2))
