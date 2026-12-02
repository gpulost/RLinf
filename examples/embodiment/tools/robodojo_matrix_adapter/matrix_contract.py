"""Validate the live one-stage/multiworld topology, not just its configuration."""
SCHEMA = 'one-stage-multiworld-v1'


def validate_topology(ranks, worlds, lanes):
    if len(ranks) != 8 or {r['rank'] for r in ranks} != set(range(8)):
        raise ValueError('expected exactly eight distinct environment ranks')
    pids = []
    for rank in ranks:
        if rank['stage_count'] != 1 or len(rank['stages']) != 1:
            raise ValueError(f"rank {rank['rank']}: expected exactly one stage")
        stage = rank['stages'][0]
        if len(stage) != worlds:
            raise ValueError(f"rank {rank['rank']}: wrong actual world count")
        for world in stage:
            if type(world['pid']) is not int or world['pid'] <= 0 or world['lanes'] != lanes:
                raise ValueError(f"rank {rank['rank']}: invalid world identity or lane count")
            pids.append(world['pid'])
    if len(set(pids)) != len(pids):
        raise ValueError('world process identities must be unique across ranks')


def configure_workload(cfg, worlds, lanes, reset_concurrency=None):
    if worlds not in (1, 2, 4) or lanes not in (4, 8, 16):
        raise ValueError('unsupported matrix dimensions')
    cfg.env.train.task_config.shared_world = True
    cfg.rollout.pipeline_stage_num = 1
    cfg.env.train.task_config.shared_world_lanes_per_world = lanes
    cfg.env.train.total_num_envs = 8 * worlds * lanes
    if reset_concurrency is not None:
        if type(reset_concurrency) is not int or reset_concurrency < 1:
            raise ValueError('reset concurrency must be a positive integer')
        cfg.env.train.task_config.shared_world_reset_concurrency = reset_concurrency


def validate_import_source(name, source, root):
    from pathlib import Path
    if not source:
        raise RuntimeError(f'{name} has no import file')
    source, root = Path(source).resolve(), Path(root).resolve()
    if not source.is_relative_to(root):
        raise RuntimeError(f'{name} import {source} is outside {root}')


def parse_gpu_map(data):
    import csv
    import io
    result = {}
    for row in csv.reader(io.StringIO(data)):
        if not row or all(not x.strip() for x in row):
            continue
        if len(row) != 2 or not row[0].strip().isdigit() or not row[1].strip():
            raise ValueError(f'invalid GPU process row: {row!r}')
        result.setdefault(int(row[0].strip()), set()).add(row[1].strip())
    if any(len(uuids) != 1 for uuids in result.values()):
        raise ValueError('a process appears on multiple GPUs')
    return result
