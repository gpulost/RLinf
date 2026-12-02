import importlib.util
import json
import pathlib
import random
import subprocess
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3] / 'examples/embodiment/tools/w1l16_candidate_probe'
spec = importlib.util.spec_from_file_location('w1_trace',ROOT/'w1l16_trace.py')
trace = importlib.util.module_from_spec(spec); spec.loader.exec_module(trace)


def fake_module():
    sw=types.SimpleNamespace()
    class Manager:
        def get_seed_scene_info(self, i): return {'model':i}
    class World:
        def __init__(self):
            self.env=types.SimpleNamespace(seed_manager=Manager())
            self._layout_rngs=[random.Random(10+i) for i in range(2)]
        def reset(self, lanes, seeds):
            pending=[random.Random() for _ in lanes]
            for rng,lane in zip(pending,lanes): rng.setstate(self._layout_rngs[lane].getstate())
            layouts=[self.env.seed_manager.get_seed_scene_info(rng.randrange(55)) for rng in pending]
            sampled=[rng.randrange(10**9) for rng in pending]
            result=sw._prepare_candidate({},layouts,sampled,0,deadline=42)
            for lane,rng in zip(lanes,pending):self._layout_rngs[lane].setstate(rng.getstate())
            return result
    sw.SharedWorld=World
    sw._prepare_candidate=lambda config,layouts,seeds,gpu,**kw:(layouts,seeds,kw)
    return sw

class TraceTest(unittest.TestCase):
    def test_capture_preserves_rng_and_replay_matches(self):
        original=fake_module(); expected=original.SharedWorld().reset([0,1],[0,0])
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            captured=fake_module(); trace.install(captured,d)
            self.assertEqual(captured.SharedWorld().reset([0,1],[0,0]),expected)
            data=json.loads((pathlib.Path(d)/'reset-00.json').read_text())
            self.assertEqual(data['status'],'complete'); self.assertEqual(len(data['attempts']),1)
            replay=fake_module(); trace.install(replay,e,d)
            world=replay.SharedWorld(); world._layout_rngs=[random.Random(90),random.Random(91)]
            self.assertEqual(world.reset([0,1],[0,0]),expected)
    def test_kit_archive_accepts_unquoted_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d); source=root/'kit_example.log'; source.write_text('evidence')
            out=root/'out';out.mkdir();(out/'probe.log').write_text(f'Logging to file: {source}\n')
            subprocess.run(['python3',str(ROOT/'archive_kit.py'),str(out)],check=True)
            self.assertEqual(json.loads((out/'kit-evidence.json').read_text())[0]['status'],'copied')
            self.assertEqual((out/'kit-evidence'/source.name).read_text(),'evidence')
    def test_input_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            captured=fake_module(); trace.install(captured,d); captured.SharedWorld().reset([0,1],[0,0])
            path=pathlib.Path(d)/'reset-00.json'; data=json.loads(path.read_text());data['attempts'][0]['sim_seeds'][0]+=1;path.write_text(json.dumps(data))
            replay=fake_module();trace.install(replay,e,d)
            with self.assertRaisesRegex(RuntimeError,'diverged'):replay.SharedWorld().reset([0,1],[0,0])

if __name__=='__main__':unittest.main()
