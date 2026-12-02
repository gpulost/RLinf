import copy
import json
import tempfile
import importlib.util
import pathlib
import os
import subprocess
from types import SimpleNamespace
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3] / 'examples/embodiment/tools/robodojo_matrix_adapter'
spec = importlib.util.spec_from_file_location('matrix_contract', ROOT / 'matrix_contract.py')
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)

class TestOneStageMatrix(unittest.TestCase):
    def test_all_workload_dimensions(self):
        for worlds in (1, 2, 4):
            for lanes in (4, 8, 16):
                cfg = SimpleNamespace(env=SimpleNamespace(train=SimpleNamespace(task_config=SimpleNamespace())), rollout=SimpleNamespace())
                contract.configure_workload(cfg, worlds, lanes)
                self.assertEqual(cfg.rollout.pipeline_stage_num, 1)
                self.assertEqual(cfg.env.train.task_config.shared_world_lanes_per_world, lanes)
                self.assertEqual(cfg.env.train.total_num_envs, 8 * worlds * lanes)
    def test_optional_reset_concurrency_is_explicit(self):
        cfg = SimpleNamespace(env=SimpleNamespace(train=SimpleNamespace(task_config=SimpleNamespace())), rollout=SimpleNamespace())
        contract.configure_workload(cfg,4,4,1)
        self.assertEqual(cfg.env.train.task_config.shared_world_reset_concurrency,1)
        with self.assertRaises(ValueError):contract.configure_workload(cfg,4,4,0)
    def test_topology_rejects_inaccurate_worlds_lanes_stages_and_duplicate_pids(self):
        ranks = [{'rank':r, 'stage_count':1, 'stages':[[{'pid':100+r*4+w,'lanes':8} for w in range(4)]]} for r in range(8)]
        contract.validate_topology(ranks,4,8)
        for mutate in (
            lambda x: x[0].update(stage_count=4),
            lambda x: x[0]['stages'][0].pop(),
            lambda x: x[0]['stages'][0][0].update(lanes=4),
            lambda x: x[0]['stages'][0][0].update(pid=x[1]['stages'][0][0]['pid']),
            lambda x: x[0].update(rank=1),
        ):
            bad=copy.deepcopy(ranks);mutate(bad)
            with self.assertRaises(ValueError):contract.validate_topology(bad,4,8)


    def test_gpu_map_detects_multi_device_and_deduplicates(self):
        self.assertEqual(contract.parse_gpu_map('42, GPU-a\n42, GPU-a\n43, GPU-b\n'),{42:{'GPU-a'},43:{'GPU-b'}})
        with self.assertRaises(ValueError):contract.parse_gpu_map('42, GPU-a\n42, GPU-b\n')
        with self.assertRaises(ValueError):contract.parse_gpu_map('invalid')
    def test_import_sources_fail_closed(self):
        contract.validate_import_source('runtime','/tmp/source/pkg/__init__.py','/tmp/source')
        with self.assertRaises(RuntimeError):contract.validate_import_source('runtime','/tmp/other/pkg.py','/tmp/source')
        with self.assertRaises(RuntimeError):contract.validate_import_source('runtime',None,'/tmp/source')
    def test_gpu_idle_check_rejects_unknown_or_busy(self):
        with tempfile.TemporaryDirectory() as d:
            fake=pathlib.Path(d)/'nvidia-smi'
            fake_ps = pathlib.Path(d) / 'ps'
            fake_ps.write_text('#!/bin/sh\nexit 0\n')
            fake_ps.chmod(0o755)
            env=dict(os.environ,PATH=d+os.pathsep+os.environ['PATH'])
            def check(script):
                fake.write_text('#!/bin/sh\n'+script);fake.chmod(0o755)
                return subprocess.run(['bash',str(ROOT/'idle_check.sh')],env=env,capture_output=True).returncode
            self.assertEqual(check('exit 42\n'),2)
            self.assertEqual(check('case "$*" in *query-gpu*) seq 0 7;; *) exit 42;; esac\n'),2)
            self.assertEqual(check('case "$*" in *query-gpu*) seq 0 7;; *) echo "123, GPU-abc, 99 MiB";; esac\n'),3)
            self.assertEqual(check('case "$*" in *query-gpu*) seq 0 7;; *) :;; esac\n'),0)
            self.assertEqual(check('case "$*" in *query-gpu*) seq 0 6;; *) :;; esac\n'),2)
            fake_ps.write_text('#!/bin/sh\necho "S ray::EnvGroup.init_worker"\n')
            self.assertEqual(check('case "$*" in *query-gpu*) seq 0 7;; *) :;; esac\n'),3)
            fake_ps.write_text('#!/bin/sh\nexit 1\n')
            self.assertEqual(check('case "$*" in *query-gpu*) seq 0 7;; *) :;; esac\n'),2)
            fake_timeout=pathlib.Path(d)/'timeout'; fake_timeout.write_text('#!/bin/sh\nexit 124\n');fake_timeout.chmod(0o755)
            self.assertEqual(check('exit 0\n'),2)
    def test_results_reject_legacy_and_accept_actual_topology(self):
        spec = importlib.util.spec_from_file_location('matrix_controller', ROOT.parent / 'robodojo_mock_matrix.py')
        controller = importlib.util.module_from_spec(spec); spec.loader.exec_module(controller)
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)
            case={'worlds_per_gpu':2,'lanes_per_world':4}
            ranks=[{'rank':r,'stage_count':1,'stages':[[{'pid':100+r*2+w,'lanes':4} for w in range(2)]]} for r in range(8)]
            resident=[{'rank':r,'gpu_uuid':str(r),'stage_count':1,'start':{'stage_count':1},'verified_start':True,'verified_end':True,'cuda_parameter_bytes':1,'non_cuda_parameter_bytes':0} for r in range(8)]
            for name,data in [('case',case),('result',{'rollout_seconds':1,'executed_steps':2,'resets':0}),('resident',{'ranks':resident}),('topology',{'schema':contract.SCHEMA,'ranks':ranks})]:
                (path/f'{name}.json').write_text(json.dumps(data))
            with self.assertRaises(ValueError):controller.read_run(path)
            result=json.loads((path/'result.json').read_text());result['schema']=contract.SCHEMA
            (path/'result.json').write_text(json.dumps(result))
            self.assertEqual(controller.read_run(path)['executed_per_second'],2)
            self.assertIsNone(controller.read_run(path)['pair_arm'])
            (path/'pair-policy-1.jsonl').touch()
            self.assertEqual(controller.read_run(path)['pair_arm'], 'unlabelled-pair')
            result['pair_arm'] = 'graph'
            (path/'result.json').write_text(json.dumps(result))
            self.assertEqual(controller.read_run(path)['pair_arm'], 'graph')

if __name__ == '__main__': unittest.main()


def test_camera_audit_requires_each_world_and_prestart_disabled():
    import pytest
    from matrix_contract import validate_camera_settings
    good = [{'rank': 0, 'stages': [[{'capture_extra_reads': 7, 'prestart_candidate': False},
                                    {'capture_extra_reads': 7, 'prestart_candidate': False}]]}]
    validate_camera_settings(good, 7)
    for field, bad in [('capture_extra_reads', 0), ('prestart_candidate', True)]:
        altered = __import__('copy').deepcopy(good)
        altered[0]['stages'][0][1][field] = bad
        with pytest.raises(ValueError):
            validate_camera_settings(altered, 7)


def test_candidate_audit_requires_stateonly_and_default_allocator():
    import copy
    import pytest
    from matrix_contract import validate_stateonly_candidate
    good = [{'rank': 0, 'stages': [[{'candidate_state_only': True, 'malloc_arena_max': None},
                                    {'candidate_state_only': True, 'malloc_arena_max': None}]]}]
    validate_stateonly_candidate(good)
    for field, bad in [('candidate_state_only', False), ('malloc_arena_max', '2')]:
        altered = copy.deepcopy(good)
        altered[0]['stages'][0][1][field] = bad
        with pytest.raises(ValueError):
            validate_stateonly_candidate(altered)


def test_optimized_worlds_require_prestart_and_live_gripper():
    import copy
    import pytest
    from matrix_contract import validate_camera_settings, validate_gripper_snapshot, validate_stateonly_candidate
    world={'capture_extra_reads':7,'prestart_candidate':True,'candidate_state_only':True,
           'malloc_arena_max':None,'gripper_snapshot':True}
    ranks=[{'rank':r,'stages':[[dict(world),dict(world)]]} for r in range(8)]
    validate_camera_settings(ranks,7,prestart=True)
    validate_stateonly_candidate(ranks);validate_gripper_snapshot(ranks)
    for key,bad in [('prestart_candidate',False),('gripper_snapshot',False),('candidate_state_only',False)]:
        changed=copy.deepcopy(ranks);changed[-1]['stages'][0][-1][key]=bad
        with pytest.raises(ValueError):
            if key=='prestart_candidate':validate_camera_settings(changed,7,prestart=True)
            elif key=='gripper_snapshot':validate_gripper_snapshot(changed)
            else:validate_stateonly_candidate(changed)


def test_stateonly_allocator_and_pooled_geometry_are_checked_per_world():
    import copy
    import pytest
    from matrix_contract import validate_pooled_geometry, validate_stateonly_candidate
    world = {'candidate_state_only': True, 'malloc_arena_max': '2',
             'pooled_geometry': 'native_instance'}
    ranks = [{'rank': rank, 'stages': [[dict(world), dict(world)]]} for rank in range(8)]
    validate_stateonly_candidate(ranks, malloc_arena_max='2')
    validate_pooled_geometry(ranks, 'native_instance')
    for key in ('malloc_arena_max', 'pooled_geometry'):
        broken = copy.deepcopy(ranks)
        del broken[-1]['stages'][0][-1][key]
        with pytest.raises(ValueError):
            if key == 'malloc_arena_max':
                validate_stateonly_candidate(broken, malloc_arena_max='2')
            else:
                validate_pooled_geometry(broken, 'native_instance')


def test_native_pool_audit_checks_every_world_and_lane():
    import copy
    import pytest
    from matrix_contract import validate_native_instance_pool
    lane = {'bodies': 181, 'instances': 181, 'colliders': 181, 'enabled_colliders': 181,
            'owned_colliders': 181, 'physics_rigid_views': 181, 'physics_shapes': 181,
            'physx_simulated_bodies': 9, 'active_layout_bodies': 9, 'collision_group_members': 200}
    audit = {'layout_count': 55, 'catalog_variants': 181, 'unique_prototypes': 181,
             'collision_matrix_verified': True, 'per_lane': [{'lane': n, **lane} for n in range(16)],
             'physics_scene_path': '/World/physicsScene',
             'physx_scene': {'nb_dynamic_rigids': 144, 'nb_active_dynamic_rigids': 144,
                             'nb_static_rigids': 16, 'nb_convex_shapes': 181,
                             'nb_trimesh_shapes': 0, 'nb_discrete_contact_pairs_total': 0,
                             'nb_discrete_contact_pairs_with_contacts': 0}}
    ranks = [{'rank': n, 'stages': [[{'pool_audit': copy.deepcopy(audit)},
                                     {'pool_audit': copy.deepcopy(audit)}]]} for n in range(8)]
    validate_native_instance_pool(ranks, 16)
    for field, value in [('bodies', 180), ('instances', 0), ('colliders', 180),
                         ('enabled_colliders', 180), ('owned_colliders', 180),
                         ('active_layout_bodies', 12), ('collision_group_members', 180), ('lane', 0),
                         ('physics_rigid_views', 180), ('physics_shapes', 180), ('physx_simulated_bodies', 8)]:
        broken = copy.deepcopy(ranks)
        broken[-1]['stages'][0][-1]['pool_audit']['per_lane'][-1][field] = value
        with pytest.raises(ValueError):
            validate_native_instance_pool(broken, 16)
    for field, value in [('layout_count', 54), ('catalog_variants', 180),
                         ('unique_prototypes', 180), ('collision_matrix_verified', False)]:
        broken = copy.deepcopy(ranks)
        broken[-1]['stages'][0][-1]['pool_audit'][field] = value
        with pytest.raises(ValueError):
            validate_native_instance_pool(broken, 16)
