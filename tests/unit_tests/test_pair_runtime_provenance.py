import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2] / 'examples/embodiment/tools/robodojo_matrix_adapter'
spec = importlib.util.spec_from_file_location('pair_provenance', ROOT / 'pair_provenance.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def modules(tmp_path):
    dex = tmp_path/'dex'; dex.mkdir(); (dex/'model.py').write_text('MODEL=1\n')
    ablation=tmp_path/'ablation_ext.py'; ablation.write_text('EXT=1\n')
    return dex, {'dexbotic.model': SimpleNamespace(__file__=str(dex/'model.py')),
                 'ablation_ext': SimpleNamespace(__file__=str(ablation))}


@pytest.mark.parametrize('role', ['mock', 'real', 'graph'])
def test_records_real_loaded_source_bytes(tmp_path, role):
    dex, loaded = modules(tmp_path)
    report=module.collect(loaded, role=role, expected_dexbotic_root=dex, policy_class='dexbotic.model.Policy')
    assert report['pair_arm']==role and report['policy_class']=='dexbotic.model.Policy'
    assert len(report['modules']['dexbotic.model']['sha256'])==64
    assert report['modules']['ablation_ext']['path'].endswith('ablation_ext.py')
    assert 'not a checkpoint' in report['scope']


def test_wrong_or_missing_model_origin_fails_closed(tmp_path):
    dex, loaded=modules(tmp_path)
    with pytest.raises(RuntimeError, match='outside pinned'):
        module.collect(loaded,role='real',expected_dexbotic_root=tmp_path/'other',policy_class='P')
    with pytest.raises(RuntimeError, match='insufficient'):
        module.collect({'ablation_ext':loaded['ablation_ext']},role='real',expected_dexbotic_root=dex,policy_class='P')


def test_checkpoint_inventory_reports_boundary(tmp_path):
    (tmp_path/'config.json').write_text('{"model":"m"}')
    (tmp_path/'weights.safetensors').write_bytes(b'example')
    result=module.checkpoint_inventory(tmp_path)
    items={x['name']:x for x in result['files']}
    assert len(items['config.json']['sha256'])==64
    assert 'sha256' not in items['weights.safetensors']
    assert 'not hashed' in result['scope']
