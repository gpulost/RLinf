"""Compare paired rollout arms without assuming which arm runs inference."""
import json
import math
import statistics
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def _nonnegative_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _arm(path, fallback):
    result = read(path / 'result.json')
    provenance = result.get('pair_arm')
    if provenance not in (None, 'mock', 'real', 'graph'):
        raise ValueError(f'{path}: invalid pair_arm')
    provenance = provenance or fallback
    for field in ('chunk_batches', 'executed_steps', 'resets'):
        if not isinstance(result.get(field), int) or isinstance(result[field], bool) or result[field] < 0:
            raise ValueError(f'{path}: invalid {field}')
    if not result['chunk_batches'] or not result['executed_steps']:
        raise ValueError(f'{path}: no valid rollout observations')
    if not _nonnegative_number(result.get('rollout_seconds')) or result['rollout_seconds'] == 0:
        raise ValueError(f'{path}: invalid rollout_seconds')

    entries = read(path / 'resident.json')['ranks']
    ranks = {}
    for row in entries:
        rank, pid, gpu = row['rank'], row['pid'], row['gpu_uuid']
        if (not isinstance(rank, int) or isinstance(rank, bool) or rank < 0 or rank in ranks
                or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0
                or not isinstance(gpu, str) or not gpu.strip()):
            raise ValueError(f'{path}: invalid or duplicate resident rank')
        ranks[rank] = (pid, gpu)
    if not ranks or len({v[0] for v in ranks.values()}) != len(ranks):
        raise ValueError(f'{path}: missing or duplicate resident policy')

    chunks = {}
    count = executed = resets = 0
    for file in sorted(path.glob('chunk-*.jsonl')):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            seed = row['seed_offset']
            if not isinstance(seed, int) or isinstance(seed, bool):
                raise ValueError(f'{path}: invalid worker seed offset')
            fields = tuple(row[k] for k in ('executed', 'terminated', 'truncated'))
            if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in fields):
                raise ValueError(f'{path}: invalid chunk observation')
            chunks.setdefault(seed, []).append(fields)
            count += 1
            executed += fields[0]
            resets += fields[1] + fields[2]
    if (not chunks or count != result['chunk_batches'] or executed != result['executed_steps']
            or resets != result['resets']):
        raise ValueError(f'{path}: missing or inconsistent chunk observations')

    hashes, times = {}, []
    for rank, (pid, _) in ranks.items():
        rows = [json.loads(s) for s in (path / f'pair-policy-{pid}.jsonl').read_text().splitlines()]
        if not rows or not any(row.get('method') == 'action' for row in rows):
            raise ValueError(f'{path}: no valid policy observations for rank {rank}')
        hashes[rank] = []
        for row in rows:
            method, batch, observation = row.get('method'), row.get('batch'), row.get('input_hash')
            if (method not in ('action', 'value') or not isinstance(batch, int) or isinstance(batch, bool)
                    or batch <= 0 or not isinstance(observation, str) or not observation.strip()
                    or not _nonnegative_number(row.get('seconds'))):
                raise ValueError(f'{path}: invalid policy observation for rank {rank}')
            hashes[rank].append((method, batch, observation))
            times.append(row['seconds'])
    return {'path': str(path), 'provenance': provenance, 'result': result,
            'gpus': {rank: gpu for rank, (_, gpu) in ranks.items()},
            'chunks': chunks, 'hashes': hashes, 'times': times}


def validate(root, baseline=None, candidate=None):
    root = Path(root)
    if (baseline is None) != (candidate is None):
        raise ValueError('baseline and candidate paths must be supplied together')
    explicit = baseline is not None
    paths = (Path(baseline), Path(candidate)) if explicit else (root / 'mock', root / 'real')
    # The established root/mock,root/real interface supplies reliable legacy labels.
    fallback = (('mock', 'real') if not explicit or tuple(p.name for p in paths) == ('mock', 'real')
                else (None, None))
    first, second = (_arm(path, label) for path, label in zip(paths, fallback))
    if first['gpus'] != second['gpus']:
        raise ValueError('GPU assignment differs')
    for field in ('chunk_batches', 'executed_steps', 'resets'):
        if first['result'][field] != second['result'][field]:
            raise ValueError('workload differs: ' + field)
    if first['chunks'] != second['chunks']:
        raise ValueError('per-worker episode or executed counts differ')
    if first['hashes'] != second['hashes']:
        raise ValueError('policy observation hashes differ; not a matched pair')
    summaries = {name: {'sum': sum(arm['times']), 'p50': statistics.median(arm['times']),
                        'calls': len(arm['times'])}
                 for name, arm in (('baseline', first), ('candidate', second))}
    answer = {'input_hashes_match': True, 'same_rank_gpu': True,
              'baseline': {'path': first['path'], 'pair_arm': first['provenance']},
              'candidate': {'path': second['path'], 'pair_arm': second['provenance']},
              'baseline_seconds': first['result']['rollout_seconds'],
              'candidate_seconds': second['result']['rollout_seconds'],
              'predict_seconds': summaries,
              'predict_time_scope': 'host wall with CUDA synchronization before and after each action/value call; includes instrumentation'}
    if (first['provenance'], second['provenance']) == ('mock', 'real'):
        answer['mock_seconds'] = answer['baseline_seconds']
        answer['real_seconds'] = answer['candidate_seconds']
        # Preserve existing root/mock,root/real clients and explicit provenance-aware callers.
        answer['predict_seconds'] = {'mock': summaries['baseline'], 'real': summaries['candidate']}
    return answer


if __name__ == '__main__':
    if len(sys.argv) == 3:
        result = validate(Path('.'), sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        result = validate(Path(sys.argv[1]))
    else:
        raise SystemExit('usage: pair_compare.py ROOT | BASELINE CANDIDATE')
    print(json.dumps(result, indent=2))
