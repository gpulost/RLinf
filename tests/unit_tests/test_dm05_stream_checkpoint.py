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
