import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
p=Path(__file__).resolve().parents[3]/'examples/embodiment/tools/robodojo_matrix_adapter/gpu_memory_guard.py'
s=importlib.util.spec_from_file_location('gpu_memory_guard',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class TestGpuGuard(unittest.TestCase):
 def test_eight_devices_and_threshold(self):
  with tempfile.TemporaryDirectory() as d:
   rows=[{'index':i,'uuid':f'GPU-{i}','used':50,'total':100} for i in range(8)]
   g=m.GpuMemoryGuard(Path(d)/'gpu.jsonl',limit_ratio=.94,query=lambda:rows)
   g.sample('rollout',2);self.assertEqual(json.loads((Path(d)/'gpu.jsonl').read_text())['rank'],2)
   rows[3]['used']=94
   with self.assertRaises(MemoryError):g.sample('rollout')
 def test_telemetry_missing_or_duplicate_fails_closed(self):
  with tempfile.TemporaryDirectory() as d:
   g=m.GpuMemoryGuard(Path(d)/'x',limit_ratio=.94,query=lambda:[])
   with self.assertRaisesRegex(MemoryError,'telemetry unavailable'):g.sample('start')
   rows=[{'index':i,'uuid':'GPU-same','used':1,'total':100} for i in range(8)]
   g=m.GpuMemoryGuard(Path(d)/'x',limit_ratio=.94,query=lambda:rows)
   with self.assertRaises(MemoryError):g.sample('start')
 def test_combined_guard_keeps_cgroup_guard(self):
  calls=[]
  class Fake:
   def __init__(self,name):self.name=name
   def sample(self,phase,rank=None):calls.append((self.name,phase,rank));return self.name
  x=m.CombinedGuard(Fake('cgroup'),Fake('gpu'))
  self.assertEqual(x.sample('run',1),'cgroup');self.assertEqual(calls,[('cgroup','run',1),('gpu','run',1)])
