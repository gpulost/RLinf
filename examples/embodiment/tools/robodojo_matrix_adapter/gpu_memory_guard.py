"""Opt-in real GPU memory pressure guard for single-node experiments."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


class GpuMemoryGuard:
    def __init__(self, output, *, limit_ratio, expected_gpus=8, query=None):
        if not 0.80 <= limit_ratio < 1:
            raise ValueError('GPU pressure limit must be in [0.80, 1)')
        self.output=Path(output);self.limit_ratio=limit_ratio;self.expected_gpus=expected_gpus
        if query is None:
            import pynvml as nv
            nv.nvmlInit()
            def query():
                rows=[]
                for index in range(nv.nvmlDeviceGetCount()):
                    handle=nv.nvmlDeviceGetHandleByIndex(index);mem=nv.nvmlDeviceGetMemoryInfo(handle)
                    uuid=nv.nvmlDeviceGetUUID(handle)
                    if isinstance(uuid,bytes):uuid=uuid.decode()
                    rows.append({'index':index,'uuid':uuid,'used':int(mem.used),'total':int(mem.total)})
                return rows
        self.query=query

    def sample(self, phase, rank=None):
        try:
            rows=self.query()
            if len(rows)!=self.expected_gpus or len({r['uuid'] for r in rows})!=self.expected_gpus:
                raise ValueError('unexpected GPU inventory')
            if any(type(r['used']) is not int or type(r['total']) is not int or
                   not 0 <= r['used'] <= r['total'] or r['total'] <= 0 for r in rows):
                raise ValueError('invalid GPU memory reading')
            record={'time_utc8':datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    'phase':phase,'rank':rank,'limit_ratio':self.limit_ratio,'gpus':rows}
            with self.output.open('a') as f:f.write(json.dumps(record)+'\n')
            if any(r['used'] >= r['total']*self.limit_ratio for r in rows):
                raise MemoryError('GPU memory exceeded configured pressure limit')
            return record
        except MemoryError:
            raise
        except Exception as exc:
            raise MemoryError(f'GPU memory telemetry unavailable: {type(exc).__name__}') from exc


class CombinedGuard:
    def __init__(self,cgroup,gpu):self.cgroup=cgroup;self.gpu=gpu
    def sample(self,phase,rank=None):
        row=self.cgroup.sample(phase,rank)
        self.gpu.sample(phase,rank)
        return row
