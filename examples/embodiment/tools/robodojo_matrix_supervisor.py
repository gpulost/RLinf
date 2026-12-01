#!/usr/bin/env python3
"""Run selected matrix cases serially, with bounded recovery after idle checks."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

CAPACITY = re.compile(r'outofmemoryerror|cuda out of memory|out of gpu memory|cuda_error_out_of_memory', re.I)
RECOVERABLE = re.compile(r'CameraNotReady|TimeoutError|timed out|RayActorError|WorkerCrashedError', re.I)


def log(message):
    print(datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), message, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--case', action='append', required=True)
    p.add_argument('--controller', type=Path, required=True)
    p.add_argument('--idle-check', type=Path, required=True)
    p.add_argument('--retry-limit', type=int, default=1)
    p.add_argument('adapter', nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not a.adapter or a.retry_limit < 0:
        p.error('adapter and nonnegative retry limit required')
    root = a.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    with (root / '.supervisor.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = []
        for case in a.case:
            for retry in range(a.retry_limit + 1):
                if subprocess.run([str(a.idle_check)], check=False).returncode:
                    raise RuntimeError('idle check failed; refusing to start or continue')
                command = [sys.executable, str(a.controller), 'run', '--resume', '--output', str(root), '--case', case, *a.adapter]
                log(f'START {case} retry={retry}')
                result = subprocess.run(command, check=False)
                if subprocess.run([str(a.idle_check)], check=False).returncode:
                    raise RuntimeError(f'{case}: GPU or worker cleanup not verified; stopping')
                if result.returncode == 0:
                    log(f'PASS {case}'); break
                attempts = sorted((root / case).glob('rep-*'), key=lambda x: x.stat().st_mtime_ns)
                path = attempts[-1] / 'adapter.log' if attempts else None
                tail = '\n'.join(path.read_text(errors='replace').splitlines()[-100:]) if path and path.exists() else ''
                if CAPACITY.search(tail):
                    log(f'CAPACITY_FAILURE {case} evidence={path}'); failures.append(case); break
                if retry < a.retry_limit and RECOVERABLE.search(tail):
                    log(f'RETRY {case} evidence={path}'); continue
                raise RuntimeError(f'{case}: unclassified or exhausted failure, see {path}')
        log('DONE capacity_failures=' + ','.join(failures))

if __name__ == '__main__': main()
