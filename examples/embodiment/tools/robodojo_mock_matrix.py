#!/usr/bin/env python3
"""Plan and summarize resident-policy RoboDojo mock runs.

The runner adapter is supplied independently after its single-case validation.
No GPU work occurs unless the ``run`` subcommand is explicitly invoked.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

WORLDS = (1, 2, 4)
LANES = (4, 8, 16)
GPUS = 8


def cases():
    return [dict(name=f'w{w}-l{l}', worlds_per_gpu=w, lanes_per_world=l,
                 gpu_count=GPUS, total_envs=GPUS*w*l)
            for w in WORLDS for l in LANES]


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.matrix.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for case in cases():
            if args.cases and case['name'] not in args.cases:
                continue
            for repetition in range(args.repetitions):
                case_root = root / case['name']
                basename = f'rep-{repetition:02d}'
                previous = sorted(case_root.glob(basename + '*'))
                if previous and not args.resume:
                    raise FileExistsError(f'{case_root / basename}: use --resume to retain previous attempts')
                complete = False
                for old in previous:
                    try:
                        status = json.loads((old / 'exit.json').read_text())
                        if status['returncode'] == 0:
                            prior = read_run(old)
                            if prior['pair_arm'] != os.environ.get('PAIR_ARM'):
                                raise RuntimeError(f'{old}: inference mode differs. Use a separate output for this mode.')
                            complete = True
                            break
                    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                        pass
                if complete:
                    print(f'SKIP {case["name"]} rep={repetition}: validated result exists', flush=True)
                    continue
                directory = case_root / basename
                if previous:
                    attempt = 1
                    while (case_root / f'{basename}-attempt-{attempt:02d}').exists():
                        attempt += 1
                    directory = case_root / f'{basename}-attempt-{attempt:02d}'
                directory.mkdir(parents=True, exist_ok=False)
                print(f'START {case["name"]} rep={repetition} directory={directory}', flush=True)
                spec = dict(case, repetition=repetition)
                (directory / 'case.json').write_text(json.dumps(spec, indent=2)+'\n')
                env = os.environ.copy()
                env.update(MATRIX_WORLDS=str(case['worlds_per_gpu']),
                           MATRIX_LANES=str(case['lanes_per_world']),
                           MATRIX_GPUS=str(GPUS), MATRIX_TOTAL_ENVS=str(case['total_envs']),
                           MATRIX_OUTPUT=str(directory))
                with (directory / 'adapter.log').open('w') as log:
                    proc = subprocess.run(args.adapter, env=env, stdout=log,
                                          stderr=subprocess.STDOUT, check=False)
                (directory / 'exit.json').write_text(json.dumps({'returncode':proc.returncode})+'\n')
                if proc.returncode:
                    raise RuntimeError(f"{case['name']} repetition {repetition} failed: {proc.returncode}")
                # A successful process without complete measurements is not a successful case.
                read_run(directory)


def read_run(directory):
    case = json.loads((directory / 'case.json').read_text())
    result = json.loads((directory / 'result.json').read_text())
    if result.get('schema') != 'one-stage-multiworld-v1':
        raise ValueError(f'{directory}: incompatible matrix topology schema')
    topology = json.loads((directory / 'topology.json').read_text())
    sys.path.insert(0, str(Path(__file__).parent / 'robodojo_matrix_adapter'))
    from matrix_contract import validate_topology
    if topology.get('schema') != result['schema']:
        raise ValueError(f'{directory}: topology schema mismatch')
    validate_topology(topology['ranks'],case['worlds_per_gpu'],case['lanes_per_world'])
    resident = json.loads((directory / 'resident.json').read_text())
    ranks = resident['ranks']
    if len(ranks) != GPUS or {r['rank'] for r in ranks} != set(range(GPUS)):
        raise ValueError(f'{directory}: expected one resident policy per rank')
    if len({r['gpu_uuid'] for r in ranks}) != GPUS:
        raise ValueError(f'{directory}: ranks do not map to distinct GPUs')
    for rank in ranks:
        if (rank.get('stage_count') != 1 or rank.get('start', {}).get('stage_count') != 1 or not rank['verified_start'] or not rank['verified_end'] or
            rank['cuda_parameter_bytes'] <= 0 or rank['non_cuda_parameter_bytes'] != 0):
            raise ValueError(f'{directory}: residency check failed for rank {rank["rank"]}')
    if result['rollout_seconds'] <= 0 or result['executed_steps'] < 0:
        raise ValueError(f'{directory}: invalid timing or executed steps')
    pair_arm = result.get('pair_arm')
    if 'pair_arm' not in result and any(directory.glob('pair-policy-*.jsonl')):
        pair_arm = 'unlabelled-pair'
    return dict(case, pair_arm=pair_arm, reset_concurrency=result.get('reset_concurrency'), seconds=result['rollout_seconds'],
                executed=result['executed_steps'],
                executed_per_second=result['executed_steps']/result['rollout_seconds'],
                resets=result['resets'])


def summary(args):
    rows = []
    for case in cases():
        directories = sorted((args.output / case['name']).glob('rep-*'))
        runs = []
        for path in directories:
            try:
                if json.loads((path / 'exit.json').read_text())['returncode'] != 0:
                    continue
                runs.append(read_run(path))
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                print(f'Ignoring incomplete {path}: {error}', file=sys.stderr)
        if not runs:
            continue
        modes = {r['reset_concurrency'] for r in runs}
        if len(modes) != 1:
            raise ValueError(f"{case['name']}: mixed reset concurrency measurements")
        arms = {r['pair_arm'] for r in runs}
        if len(arms) != 1 or 'unlabelled-pair' in arms:
            raise ValueError(f"{case['name']}: cannot aggregate mixed or unlabelled inference arms")
        rows.append(dict(case=case['name'], pair_arm=next(iter(arms)), reset_concurrency=next(iter(modes)), repeats=len(runs), envs=case['total_envs'],
                         median_seconds=statistics.median(r['seconds'] for r in runs),
                         median_executed_per_second=statistics.median(r['executed_per_second'] for r in runs),
                         median_resets=statistics.median(r['resets'] for r in runs)))
    if rows:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    subs.add_parser('plan')
    r=subs.add_parser('run')
    r.add_argument('--output',type=Path,required=True)
    r.add_argument('--repetitions',type=int,default=1)
    r.add_argument('--resume',action='store_true',help='skip validated runs and preserve incomplete attempts')
    r.add_argument('--case',dest='cases',action='append',choices=[c['name'] for c in cases()],help='run only these cases; repeat to select more')
    r.add_argument('adapter',nargs=argparse.REMAINDER)
    s=subs.add_parser('summary')
    s.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command == 'plan': print(json.dumps(cases(),indent=2))
    elif args.command == 'summary': summary(args)
    else:
        if args.repetitions < 1 or not args.adapter: parser.error('positive repetitions and adapter command required')
        run(args)

if __name__=='__main__': main()
