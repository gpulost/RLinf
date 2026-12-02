import numpy as np
from policy_input_trace import save_policy_input


def test_opt_in_owned_policy_inputs(tmp_path,monkeypatch):
    monkeypatch.setenv('MOCK_OUTPUT',str(tmp_path))
    monkeypatch.delenv('SFT80000_TRACE_INPUTS',raising=False)
    images=tuple(np.full((2,4,5,3),i,dtype=np.uint8) for i in range(3))
    states=np.arange(28,dtype=np.float32).reshape(2,14)
    instructions=['first','second']
    assert save_policy_input(images,states,instructions,0) is None
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv('SFT80000_TRACE_INPUTS','1')
    path=save_policy_input(images,states,instructions,0)
    with np.load(path,allow_pickle=False) as saved:
        assert np.array_equal(saved['head'],images[0])
        assert np.array_equal(saved['left_wrist'],images[1])
        assert np.array_equal(saved['right_wrist'],images[2])
        assert np.array_equal(saved['states'],states)
        assert saved['instructions'].tolist()==instructions
    assert np.array_equal(states,np.arange(28,dtype=np.float32).reshape(2,14))
