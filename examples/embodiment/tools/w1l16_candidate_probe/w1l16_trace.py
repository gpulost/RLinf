"""Diagnostic recording/replay of the existing SharedWorld RNG, without changing sampling."""
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path


def digest(value):
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()


def tuple_tree(value):
    return tuple(tuple_tree(x) for x in value) if isinstance(value, list) else value


def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.trace-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def install(sw, output, replay=None):
    output = Path(output)
    counter = {'reset': 0}
    original_reset = sw.SharedWorld.reset
    original_prepare = sw._prepare_candidate
    context = {'value': None}

    def prepare(config, layouts, seeds, gpu, **kwargs):
        c = context['value']
        if c is None:
            return original_prepare(config, layouts, seeds, gpu, **kwargs)
        try:
            ids = [c['lookup'][id(layout)][0] for layout in layouts]
        except KeyError as error:
            raise RuntimeError('cannot identify candidate layout from inventory') from error
        attempt = {'layout_ids': ids, 'layout_sha256': [digest(x) for x in layouts],
                   'sim_seeds': list(seeds)}
        index = len(c['attempts'])
        if c['expected'] is not None:
            old = c['expected']['attempts']
            if index >= len(old) or attempt != old[index]:
                raise RuntimeError(f'replay candidate inputs diverged at attempt {index}')
        c['attempts'].append(attempt)
        write_atomic(c['file'], c['document'])
        return original_prepare(config, layouts, seeds, gpu, **kwargs)

    def reset(self, lanes, seeds):
        index = counter['reset']; counter['reset'] += 1
        expected = None
        if replay:
            expected = json.loads((Path(replay) / f'reset-{index:02}.json').read_text())
            if expected['lanes'] != list(lanes):
                raise RuntimeError('replay reset lane set differs')
            for lane, state in zip(lanes, expected['rng_before'], strict=True):
                self._layout_rngs[lane].setstate(tuple_tree(state))
        doc = {'schema': 1, 'reset': index, 'lanes': list(lanes),
               'input_seeds': list(seeds),
               'rng_before': [self._layout_rngs[i].getstate() for i in lanes],
               'attempts': [], 'status': 'started'}
        c = {'lookup': {}, 'attempts': doc['attempts'], 'expected': expected,
             'file': output / f'reset-{index:02}.json', 'document': doc}
        write_atomic(c['file'], doc)
        manager = self.env.seed_manager
        get = manager.get_seed_scene_info
        def tracked(index):
            value = get(index)
            c['lookup'][id(value)] = (int(index), value)
            return value
        manager.get_seed_scene_info = tracked
        context['value'] = c
        try:
            result = original_reset(self, lanes, seeds)
            if expected is not None and len(c['attempts']) != len(expected['attempts']):
                raise RuntimeError('replay used a different number of candidate attempts')
            doc['status'] = 'complete'
            return result
        except BaseException as error:
            doc['status'] = 'error'
            doc['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            context['value'] = None
            manager.get_seed_scene_info = get
            write_atomic(c['file'], doc)
    sw._prepare_candidate = prepare
    sw.SharedWorld.reset = reset
