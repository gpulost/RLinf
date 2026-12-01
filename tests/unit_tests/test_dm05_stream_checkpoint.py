import pytest
from rlinf.hybrid_engines.fsdp import dm05_stream_checkpoint as stream


def test_collective_call_succeeds_only_when_all_ranks_succeed(monkeypatch):
    monkeypatch.setattr(stream.dist, 'get_world_size', lambda: 2)
    monkeypatch.setattr(stream.dist, 'all_gather_object', lambda output, local: output.__setitem__(slice(None), [local, None]))
    assert stream.collective_call(lambda: 42, 'test') == 42
    with pytest.raises(RuntimeError, match='test failed across ranks.*ValueError'):
        stream.collective_call(lambda: (_ for _ in ()).throw(ValueError('bad')), 'test')


def test_collective_call_propagates_peer_failure(monkeypatch):
    monkeypatch.setattr(stream.dist, 'get_world_size', lambda: 2)
    monkeypatch.setattr(stream.dist, 'all_gather_object', lambda output, local: output.__setitem__(slice(None), [local, 'OSError: peer failure']))
    with pytest.raises(RuntimeError, match='peer failure'):
        stream.collective_call(lambda: 42, 'checkpoint')


def _mismatched_keys_worker(rank, root):
    import datetime
    import json
    from pathlib import Path
    import torch
    import torch.distributed as dist
    import rlinf.utils.utils as utils
    dist.init_process_group('gloo', init_method='file://'+root+'/store', rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=10))
    stream.validate=lambda model: None
    stream.direct_state=lambda model: {'common':torch.tensor([1]), **({'extra':torch.tensor([2])} if rank==0 else {})}
    utils.get_rng_state=lambda: {}
    try:
        stream.save(None,None,None,root+'/checkpoint',0)
    except Exception as error:
        (Path(root)/f'error-{rank}.json').write_text(json.dumps({'type':type(error).__name__, 'message':str(error)}))
    finally:
        dist.destroy_process_group()


def test_different_model_state_keys_fail_on_both_ranks(tmp_path):
    import json
    import torch.multiprocessing as mp
    mp.spawn(_mismatched_keys_worker,args=(str(tmp_path),),nprocs=2,join=True)
    for rank in range(2):
        error=json.loads((tmp_path/f'error-{rank}.json').read_text())
        assert error['type']=='ValueError' and 'extra' in error['message']
