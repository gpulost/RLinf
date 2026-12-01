# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU contracts for the narrowly scoped FSDP frozen embedding repair."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.distributed.fsdp._flat_param import HandleTrainingState

from rlinf.algorithms.dm05_gradient_sync import restore_frozen_dm05_embedding_identity


class FakeFSDP:
    def __init__(self, module, handle=None):
        self.module = module
        self._handle = handle

    def __getattr__(self, name):
        return getattr(self.module, name)


@pytest.fixture
def case(monkeypatch):
    import torch.distributed.fsdp as fsdp
    monkeypatch.setattr(fsdp, "FullyShardedDataParallel", FakeFSDP)
    storage = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    original = nn.Parameter(storage[:3, :4], requires_grad=False)
    owner = nn.Embedding(3, 4)
    owner.weight = original
    head = nn.Linear(4, 3, bias=False)
    head.weight = original
    flat = storage.reshape(-1)
    flat._param_infos = [SimpleNamespace(param_name="weight", module=owner)]
    flat._params = [original]
    handle = SimpleNamespace(flat_param=flat, uses_sharded_strategy=False,
                             _use_orig_params=True, _training_state=HandleTrainingState.IDLE)
    calls = []
    def restore(*, as_params):
        assert as_params
        calls.append(1)
        owner._parameters["weight"] = original
    handle._use_unsharded_views = restore
    embedding = FakeFSDP(owner, handle)
    vlm = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(embed_tokens=embedding)), lm_head=head)
    model = FakeFSDP(SimpleNamespace(dm05=SimpleNamespace(model=SimpleNamespace(vlm=vlm))))
    owner._parameters["weight"] = original.detach()
    return SimpleNamespace(model=model, owner=owner, head=head, flat=flat, handle=handle,
                           original=original, storage=storage, calls=calls)


def test_restores_only_frozen_identity_without_touching_other_gradients(case):
    trainable = nn.Parameter(torch.tensor([1., 2.]))
    trainable.grad = torch.tensor([3., 4.])
    grad = trainable.grad
    before = grad.clone()
    assert restore_frozen_dm05_embedding_identity(case.model)
    assert case.owner.weight is case.head.weight is case.original
    assert case.calls == [1]
    assert trainable.grad is grad and torch.equal(trainable.grad, before)
    assert not restore_frozen_dm05_embedding_identity(case.model)
    assert case.calls == [1]


@pytest.mark.parametrize("change", [
    "different_storage", "offset", "shape", "stride", "dtype", "device",
    "replacement_parameter", "head_storage", "head_offset", "head_same_storage_new_parameter", "original_grad",
    "current_grad", "head_grad", "flat_grad", "trainable", "sharded", "not_original",
    "not_idle", "other_weight", "multiple_params", "flat_storage", "missing_handle",
])
def test_refuses_unsafe_rebinding_without_mutating_parameter(case, change):
    q = case.owner.weight
    if change == "different_storage": case.owner._parameters["weight"] = q.clone()
    elif change == "offset": case.owner._parameters["weight"] = case.storage[1:4, :4]
    elif change == "shape": case.owner._parameters["weight"] = q.reshape(-1)
    elif change == "stride": case.owner._parameters["weight"] = q.as_strided(q.shape, (1, 3))
    elif change == "dtype": case.owner._parameters["weight"] = q.to(torch.float64)
    elif change == "device": case.owner._parameters["weight"] = torch.empty(q.shape, device="meta")
    elif change == "replacement_parameter": case.owner._parameters["weight"] = nn.Parameter(q, requires_grad=False)
    elif change == "head_storage": case.head.weight = nn.Parameter(q.clone(), requires_grad=False)
    elif change == "head_offset": case.head.weight = nn.Parameter(case.storage[1:4, :4], requires_grad=False)
    elif change == "head_same_storage_new_parameter": case.head.weight = nn.Parameter(q, requires_grad=False)
    elif change == "original_grad": case.original.grad = torch.ones_like(case.original)
    elif change == "current_grad": q.grad = torch.ones_like(q)
    elif change == "head_grad": case.head.weight.grad = torch.ones_like(case.head.weight)
    elif change == "flat_grad": case.flat.grad = torch.ones_like(case.flat)
    elif change == "trainable": case.original.requires_grad_(True)
    elif change == "sharded": case.handle.uses_sharded_strategy = True
    elif change == "not_original": case.handle._use_orig_params = False
    elif change == "not_idle": case.handle._training_state = HandleTrainingState.FORWARD
    elif change == "other_weight": case.flat._param_infos[0].module = nn.Embedding(3, 4)
    elif change == "multiple_params": case.flat._params.append(case.original)
    elif change == "flat_storage": case.handle.flat_param = case.flat.clone()
    elif change == "missing_handle": case.model.module.dm05.model.vlm.model.language_model.embed_tokens._handle = None
    before = case.owner.weight
    with pytest.raises(RuntimeError, match="Cannot restore frozen DM05 embedding"):
        restore_frozen_dm05_embedding_identity(case.model)
    assert case.owner.weight is before
    assert case.calls == []
