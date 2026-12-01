"""Sample all GPUs and their NVML processes; stop by signalling this PID."""
import json
import signal
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import pynvml as nv

running = True

def stop(_signum, _frame):
    global running
    running = False

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
nv.nvmlInit()
devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
try:
    with open(sys.argv[1], 'x', buffering=1) as out:
        while running:
            start = time.monotonic()
            sample = {'time': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'gpus': []}
            for i, device in enumerate(devices):
                memory = nv.nvmlDeviceGetMemoryInfo(device)
                processes = {}
                for kind, read in [('compute', nv.nvmlDeviceGetComputeRunningProcesses), ('graphics', nv.nvmlDeviceGetGraphicsRunningProcesses)]:
                    for proc in read(device):
                        record = processes.setdefault(proc.pid, {'pid': proc.pid, 'memory_bytes': int(proc.usedGpuMemory), 'kinds': []})
                        record['memory_bytes'] = max(record['memory_bytes'], int(proc.usedGpuMemory))
                        record['kinds'].append(kind)
                sample['gpus'].append({'index': i, 'used_bytes': memory.used, 'total_bytes': memory.total, 'utilization_percent': nv.nvmlDeviceGetUtilizationRates(device).gpu, 'processes': list(processes.values())})
            out.write(json.dumps(sample, separators=(',', ':')) + '\n')
            time.sleep(max(0, 0.5 - (time.monotonic() - start)))
finally:
    nv.nvmlShutdown()
