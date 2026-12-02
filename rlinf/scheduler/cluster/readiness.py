"""Optional bounded waiting for an externally managed Ray cluster."""
import math
import os
import time


def require_external_ray():
    return os.environ.get('RLINF_REQUIRE_EXTERNAL_RAY') == '1'


def ray_address():
    if not require_external_ray():
        return 'auto'
    address = os.environ.get('RAY_ADDRESS', '').strip()
    if not address or address in ('auto', 'local'):
        raise ValueError('RLINF_REQUIRE_EXTERNAL_RAY requires an explicit RAY_ADDRESS')
    return address


def wait_for_nodes(get_nodes, expected, logger, *, clock=time.monotonic, sleep=time.sleep):
    raw=os.environ.get('RLINF_CLUSTER_WAIT_TIMEOUT_S')
    timeout=None if raw is None else float(raw)
    if timeout is not None and (not math.isfinite(timeout) or timeout<=0):
        raise ValueError('RLINF_CLUSTER_WAIT_TIMEOUT_S must be positive and finite')
    deadline=None if timeout is None else clock()+timeout
    while len(nodes:=get_nodes())<expected:
        if deadline is not None and clock()>=deadline:
            raise TimeoutError(f'Ray cluster has {len(nodes)}/{expected} nodes after {timeout}s')
        logger.warning('Waiting for %s nodes to be ready, currently %s nodes available.',expected,len(nodes))
        sleep(1)
