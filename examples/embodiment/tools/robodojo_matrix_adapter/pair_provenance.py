"""Record loaded rollout source files at policy construction, outside timed calls."""
import hashlib
import json
import os
from pathlib import Path
import sys


def collect(modules, *, role, expected_dexbotic_root, policy_class):
    if role not in ('mock', 'real', 'graph'):
        raise ValueError('pair provenance needs an explicit arm')
    expected = Path(expected_dexbotic_root).resolve()
    files = {}
    for name, module in list(modules.items()):
        if not (name == 'ablation_ext' or name == 'instrumentation'
                or name == 'dexbotic' or name.startswith('dexbotic.')):
            continue
        source = getattr(module, '__file__', None)
        if not source:
            continue
        path = Path(source).resolve()
        if name == 'dexbotic' or name.startswith('dexbotic.'):
            if not path.is_relative_to(expected):
                raise RuntimeError(f'rollout module {name} loaded outside pinned dexbotic root: {path}')
        if path.suffix not in ('.py', '.pyc'):
            continue
        files[name] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if not any(name.startswith('dexbotic.') for name in files) or 'ablation_ext' not in files:
        raise RuntimeError('insufficient rollout source evidence')
    return {'pair_arm': role, 'pid': os.getpid(), 'group': os.environ.get('GROUP_NAME'),
            'policy_class': policy_class, 'expected_dexbotic_root': str(expected),
            'modules': files, 'scope': 'file bytes at policy construction; not a checkpoint or loaded-bytecode digest'}


def checkpoint_inventory(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise RuntimeError(f'checkpoint directory missing: {root}')
    files = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        stat = path.stat()
        item = {'name': path.name, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        if path.suffix == '.json':
            item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append(item)
    if not files:
        raise RuntimeError(f'checkpoint directory is empty: {root}')
    receipt_path = root / 'download-receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
    return {'path': str(root), 'files': files,
            'receipt_claimed_sha256': receipt.get('sha256') if isinstance(receipt, dict) else None,
            'scope': 'file sizes/mtimes and JSON hashes; weight bytes are not hashed; receipt digest is not reverified'}


def write_for_policy(policy, cfg):
    role = os.environ.get('PAIR_ARM')
    if role is None:
        return
    if os.environ.get('GROUP_NAME') != 'RolloutGroup':
        raise RuntimeError('policy source evidence was requested outside RolloutGroup')
    root = os.environ['GRAPH_DEXBOTIC_ROOT'] if role == 'graph' else os.environ['PAIR_BASE_DEXBOTIC_ROOT']
    cls = type(policy)
    report = collect(sys.modules, role=role, expected_dexbotic_root=root,
                     policy_class=f'{cls.__module__}.{cls.__qualname__}')
    ablation = Path(report['modules']['ablation_ext']['path']).resolve()
    if not ablation.is_relative_to(Path(os.environ['PAIR_ABLATION_ROOT']).resolve()):
        raise RuntimeError(f'ablation source is outside pinned root: {ablation}')
    report['checkpoint'] = checkpoint_inventory(cfg.model_path)
    path = Path(os.environ['MOCK_OUTPUT']) / f'pair-provenance-{os.getpid()}.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, sort_keys=True, indent=2) + '\n')
    os.replace(temporary, path)
