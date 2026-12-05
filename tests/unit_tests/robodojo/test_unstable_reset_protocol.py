# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import MagicMock

import pytest
import ray
import torch

from rlinf.envs.sim.robodojo.robodojo_env import (
    RoboDojoEnv,
    _is_unstable_scene,
    _RemoteVectorEnv,
)


class UnStableError(Exception):
    pass


def remote(detail):
    cause = RuntimeError(detail)
    return ray.exceptions.RayTaskError("reset", "Ray traceback", cause)


def traceback_of(name, message="bad layout"):
    return f'Traceback (most recent call last):\n  File "worker.py", line 1, in reset\n    raise error\n{name}: {message}'


@pytest.mark.parametrize(
    "error,expected",
    [
        (UnStableError("bad"), True),
        (remote(traceback_of("utils.cluttered_generator.UnStableError")), True),
        (
            remote(
                traceback_of(
                    "robodojo_runtime.shared_world._CandidateUnstable",
                    "UnStableError: bad",
                )
            ),
            True,
        ),
        (
            remote(
                traceback_of(
                    "robodojo_runtime.shared_world.RandomSceneUnstableExhausted",
                    "UnStableError",
                )
            ),
            False,
        ),
        (
            remote(
                traceback_of(
                    "robodojo_runtime.shared_world._CandidateCleanupError",
                    "UnStableError",
                )
            ),
            False,
        ),
        (remote("UnStableError"), False),
        (RuntimeError("UnStableError"), False),
        (remote(traceback_of("RuntimeError", "UnStableError: forged")), False),
        (
            remote(
                traceback_of("UnStableError")
                + "\n\nDuring handling of the above exception, another exception occurred:\n\n"
                + traceback_of("RuntimeError", "cleanup failure")
            ),
            False,
        ),
        (
            remote(
                traceback_of("_CandidateCleanupError", "unsafe")
                + "\n"
                + traceback_of("UnStableError")
            ),
            False,
        ),
    ],
)
def test_error_protocol(error, expected):
    assert _is_unstable_scene(error) is expected


def make_env(monkeypatch, errors):
    env = RoboDojoEnv.__new__(RoboDojoEnv)
    env.reset_state_ids = torch.tensor([10, 20])
    env._session_ids = None
    env.venv = _RemoteVectorEnv.__new__(_RemoteVectorEnv)
    env.venv._process = MagicMock()
    env._extract_obs_image = lambda _: "observation"
    env._reset_metrics = MagicMock()
    env.update_reset_state_ids = MagicMock(
        side_effect=lambda _: setattr(env, "reset_state_ids", torch.tensor([11, 21]))
    )

    def get(_):
        if errors:
            raise errors.pop(0)
        return []

    monkeypatch.setattr(ray, "get", get)
    return env


@pytest.mark.parametrize("explicit", [False, True])
def test_retry_preserves_or_replaces_seeds(monkeypatch, explicit):
    env = make_env(monkeypatch, [remote(traceback_of("UnStableError"))])
    env.reset(env_idx=[0], env_seeds=[10, 20] if explicit else None)
    calls = env.venv._process.reset.remote.call_args_list
    assert [c.kwargs["env_seeds"] for c in calls] == [
        [10, 20],
        [10, 20] if explicit else [11, 21],
    ]
    assert env.update_reset_state_ids.call_count == (0 if explicit else 1)


@pytest.mark.parametrize(
    "name", ["_CandidateCleanupError", "RandomSceneUnstableExhausted"]
)
def test_terminal_failure_is_never_retried(monkeypatch, name):
    failure = remote(traceback_of(name, "UnStableError: original failure"))
    env = make_env(monkeypatch, [failure])
    with pytest.raises(ray.exceptions.RayTaskError) as caught:
        env.reset()
    assert caught.value is failure
    assert env.venv._process.reset.remote.call_count == 1
    env.update_reset_state_ids.assert_not_called()


def test_retryable_failure_stops_after_eight_attempts(monkeypatch):
    failures = [remote(traceback_of("UnStableError")) for _ in range(8)]
    last = failures[-1]
    env = make_env(monkeypatch, failures)
    with pytest.raises(ray.exceptions.RayTaskError) as caught:
        env.reset()
    assert caught.value is last
    assert env.venv._process.reset.remote.call_count == 8
    assert env.update_reset_state_ids.call_count == 7


def test_real_cleanup_serialization_keeps_original_failure():
    # Same multiline terminal message as the spawned candidate cleanup failure.
    detail = """Traceback (most recent call last):
  File "shared_world.py", line 1, in _prepare_candidate_once
    raise RuntimeError("Candidate did not close normally")
RuntimeError: Candidate did not close normally (exit=1, forced=False)

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "shared_world.py", line 2, in _prepare_candidate_once
    raise _CandidateCleanupError("Could not safely clean up")
robodojo_runtime.shared_world._CandidateCleanupError: Could not safely clean up RoboDojo reset candidate; original candidate failure:
{'lanes': (0,), 'detail': 'UnStableError: unstable fixture'}"""
    assert not _is_unstable_scene(remote(detail))
