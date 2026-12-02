import pytest
from ujitso_cache import add_cache_args


def test_cache_args_opt_in_and_conflicts(tmp_path):
    assert add_cache_args('--existing=1',None)=='--existing=1'
    result=add_cache_args('--existing=1',str(tmp_path))
    assert '--/persistent/physics/useLocalMeshCache=true' in result
    assert f'--/UJITSO/datastore/localCachePath={tmp_path}' in result
    with pytest.raises(ValueError):add_cache_args('', 'relative')
    with pytest.raises(ValueError):add_cache_args('--/UJITSO/datastore/localCachePath=x',str(tmp_path))
    spaced=tmp_path/'with space';spaced.mkdir()
    with pytest.raises(ValueError):add_cache_args('',str(spaced))
