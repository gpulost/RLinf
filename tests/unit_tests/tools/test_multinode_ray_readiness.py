"""CPU-only checks for opt-in external Ray startup safeguards."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

path=Path(__file__).resolve().parents[3]/'rlinf/scheduler/cluster/readiness.py'
spec=importlib.util.spec_from_file_location('ray_readiness',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_external_requirement_is_opt_in(monkeypatch):
    monkeypatch.delenv('RLINF_REQUIRE_EXTERNAL_RAY',raising=False)
    assert not m.require_external_ray()
    monkeypatch.setenv('RLINF_REQUIRE_EXTERNAL_RAY','1')
    assert m.require_external_ray()


def test_waits_for_both_nodes_with_finite_deadline(monkeypatch):
    monkeypatch.setenv('RLINF_CLUSTER_WAIT_TIMEOUT_S','2')
    ticks=iter([0,0,1,2]);logs=[]
    with pytest.raises(TimeoutError,match='1/2'):
        m.wait_for_nodes(lambda:[1],2,SimpleNamespace(warning=lambda *x:logs.append(x)),
                         clock=lambda:next(ticks),sleep=lambda _:None)
    assert len(logs)==2


def test_wait_returns_when_nodes_arrive_and_rejects_bad_timeout(monkeypatch):
    monkeypatch.setenv('RLINF_CLUSTER_WAIT_TIMEOUT_S','3')
    rows=iter([[1],[1,2]])
    m.wait_for_nodes(lambda:next(rows),2,SimpleNamespace(warning=lambda *x:None),
                     clock=lambda:0,sleep=lambda _:None)
    for val in ('0','-1','nan','inf'):
        monkeypatch.setenv('RLINF_CLUSTER_WAIT_TIMEOUT_S',val)
        with pytest.raises(ValueError):m.wait_for_nodes(lambda:[],2,SimpleNamespace(warning=lambda *x:None))


def test_pins_requested_external_endpoint(monkeypatch):
    monkeypatch.setenv("RLINF_REQUIRE_EXTERNAL_RAY", "1")
    for value in ("", "auto", "local"):
        monkeypatch.setenv("RAY_ADDRESS", value)
        with pytest.raises(ValueError, match="explicit RAY_ADDRESS"):
            m.ray_address()
    monkeypatch.setenv("RAY_ADDRESS", "10.0.0.2:6399")
    assert m.ray_address() == "10.0.0.2:6399"
    monkeypatch.delenv("RLINF_REQUIRE_EXTERNAL_RAY")
    assert m.ray_address() == "auto"
