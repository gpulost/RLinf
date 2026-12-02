import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]/'examples/embodiment/tools/robodojo_matrix_adapter'

def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def test_observation_hash_and_real_inference_discard(monkeypatch,tmp_path):
    ext=load('mock_ext');monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    obs={'main_images':torch.ones((2,2,2,3),dtype=torch.uint8),'wrist_images':None,'states':torch.zeros((2,14)),'task_descriptions':['a','b']}
    initial=ext._input_hash(obs);obs['states'][0,0]=1
    assert initial!=ext._input_hash(obs)
    calls=[];monkeypatch.setenv('MOCK_OUTPUT',str(tmp_path));monkeypatch.setenv('PAIR_ARM','real')
    actions,aux=ext._run_and_discard(None,'action',obs,lambda **kw:calls.append(kw),{})
    assert len(calls)==1 and actions.shape==(2,50,14) and not actions.any()
    monkeypatch.setenv('PAIR_ARM','mock')
    actions2,_=ext._run_and_discard(None,'action',obs,lambda **kw:pytest.fail('mock called real'),{})
    assert torch.equal(actions,actions2)
    rows=[json.loads(x) for x in next(tmp_path.glob('pair-policy-*.jsonl')).read_text().splitlines()]
    assert len(rows)==2 and rows[0]['input_hash']==rows[1]['input_hash']

def test_unmatched_observations_rejected(tmp_path):
    compare=load('pair_compare')
    for arm in ('mock','real'):
        d=tmp_path/arm;d.mkdir();(d/'result.json').write_text(json.dumps({'chunk_batches':1,'executed_steps':1,'resets':0,'rollout_seconds':1}))
        (d/'resident.json').write_text(json.dumps({'ranks':[{'rank':0,'pid':1,'gpu_uuid':'g'}]}))
        (d/'chunk-1.jsonl').write_text(json.dumps({'seed_offset':0,'executed':1,'terminated':0,'truncated':0})+'\n')
        (d/'pair-policy-1.jsonl').write_text(json.dumps({'method':'action','batch':1,'input_hash':arm,'seconds':1})+'\n')
    with pytest.raises(ValueError,match='not a matched pair'):compare.validate(tmp_path)


def test_graph_arm_executes_original_and_records_stats(monkeypatch,tmp_path):
    ext=load('mock_ext');monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setenv('MOCK_OUTPUT',str(tmp_path));monkeypatch.setenv('PAIR_ARM','graph')
    class Model:
        replays=0
        def native_decode_graph_stats(self):return {'replays':self.replays,'fallbacks':0}
    model=Model();policy=type('P',(),{'dm05':model})()
    obs={'main_images':torch.ones((1,2,2,3),dtype=torch.uint8),'wrist_images':None,'states':torch.zeros((1,14)),'task_descriptions':['a']}
    def original(**kwargs):model.replays+=3
    actions,_=ext._run_and_discard(policy,'action',obs,original,{})
    assert not actions.any()
    row=json.loads(next(tmp_path.glob('pair-policy-*.jsonl')).read_text())
    assert row['graph_before']['replays']==0 and row['graph_after']['replays']==3
