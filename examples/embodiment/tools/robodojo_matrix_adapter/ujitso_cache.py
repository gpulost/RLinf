"""Validate an explicitly requested private UJITSO cache location."""
import os
from pathlib import Path


def add_cache_args(existing, cache_dir):
    if cache_dir is None:
        return existing
    path=Path(cache_dir)
    if not path.is_absolute() or not path.is_dir() or not os.access(path,os.W_OK):
        raise ValueError('UJITSO cache must be an existing writable absolute directory')
    path=path.resolve(strict=True)
    # IsaacLab AppLauncher splits kit_args on whitespace rather than shlex.
    if any(c.isspace() for c in str(path)):
        raise ValueError('UJITSO cache path cannot contain whitespace')
    existing=str(existing or '')
    if '/UJITSO/datastore/localCachePath' in existing or '/persistent/physics/useLocalMeshCache' in existing:
        raise ValueError('kit_args already specify conflicting UJITSO cache settings')
    return (existing+' --/persistent/physics/useLocalMeshCache=true '
            +'--/UJITSO/datastore/localCachePath='+str(path)).strip()
