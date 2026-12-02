"""Regression tests for paired-inference evidence and arm provenance."""
import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / 'examples/embodiment/tools/robodojo_matrix_adapter/pair_compare.py'
spec = importlib.util.spec_from_file_location('pair_compare_provenance', MODULE)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def write(path, value):
    path.write_text(json.dumps(value) + '\n')


def arm(path, provenance=None):
    path.mkdir()
    result = {'chunk_batches': 1, 'executed_steps': 8, 'resets': 0, 'rollout_seconds': 5.0}
    if provenance is not None:
        result['pair_arm'] = provenance
    write(path / 'result.json', result)
    write(path / 'resident.json', {'ranks': [{'rank': 0, 'pid': 12, 'gpu_uuid': 'GPU-0'}]})
    write(path / 'chunk-12.jsonl', {'seed_offset': 3, 'executed': 8, 'terminated': 0, 'truncated': 0})
    write(path / 'pair-policy-12.jsonl', {'method': 'action', 'batch': 2, 'input_hash': 'abc', 'seconds': 1.0})
    return path


def test_explicit_real_and_graph_are_labelled_without_mock_claim(tmp_path):
    baseline, candidate = arm(tmp_path/'a', 'real'), arm(tmp_path/'b', 'graph')
    result = compare.validate(tmp_path, baseline, candidate)
    assert (result['baseline']['pair_arm'], result['candidate']['pair_arm']) == ('real', 'graph')
    assert result['baseline_seconds'] == result['candidate_seconds'] == 5
    assert set(result['predict_seconds']) == {'baseline', 'candidate'}
    assert 'mock_seconds' not in result and 'real_seconds' not in result
    assert 'only in real' not in result['predict_time_scope']


def test_legacy_root_mock_real_keeps_fields(tmp_path):
    arm(tmp_path/'mock'); arm(tmp_path/'real')
    result = compare.validate(tmp_path)
    assert (result['mock_seconds'], result['real_seconds']) == (5, 5)
    assert set(result['predict_seconds']) == {'mock', 'real'}
    assert result['baseline']['pair_arm'] == 'mock'


def test_explicit_legacy_named_paths_keep_aliases(tmp_path):
    first, second = arm(tmp_path/'mock'), arm(tmp_path/'real')
    result = compare.validate(tmp_path, first, second)
    assert (result['mock_seconds'], result['real_seconds']) == (5, 5)
    assert set(result['predict_seconds']) == {'mock', 'real'}


def test_explicit_legacy_unknown_does_not_guess(tmp_path):
    first, second = arm(tmp_path/'first'), arm(tmp_path/'second')
    result = compare.validate(tmp_path, first, second)
    assert result['baseline']['pair_arm'] is None
    assert result['candidate']['pair_arm'] is None
    assert 'mock_seconds' not in result


def test_explicit_mock_real_metadata_still_exposes_legacy_aliases(tmp_path):
    result = compare.validate(tmp_path, arm(tmp_path/'first', 'mock'), arm(tmp_path/'second', 'real'))
    assert result['mock_seconds'] == result['real_seconds'] == 5


@pytest.mark.parametrize('mutation', ['empty_ranks', 'empty_chunks', 'empty_policy', 'empty_hash', 'zero_executed', 'missing_policy'])
def test_empty_or_missing_evidence_is_rejected(tmp_path, mutation):
    first, second = arm(tmp_path/'first'), arm(tmp_path/'second')
    for p in (first, second):
        if mutation == 'empty_ranks': write(p/'resident.json', {'ranks': []})
        elif mutation == 'empty_chunks': (p/'chunk-12.jsonl').write_text('')
        elif mutation == 'empty_policy': (p/'pair-policy-12.jsonl').write_text('')
        elif mutation == 'empty_hash': write(p/'pair-policy-12.jsonl', {'method':'action','batch':2,'input_hash':'','seconds':1})
        elif mutation == 'zero_executed': write(p/'result.json', {'chunk_batches':0,'executed_steps':0,'resets':0,'rollout_seconds':5})
        elif mutation == 'missing_policy': (p/'pair-policy-12.jsonl').unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        compare.validate(tmp_path, first, second)


def test_partial_explicit_paths_rejected(tmp_path):
    with pytest.raises(ValueError, match='supplied together'):
        compare.validate(tmp_path, tmp_path/'first')
