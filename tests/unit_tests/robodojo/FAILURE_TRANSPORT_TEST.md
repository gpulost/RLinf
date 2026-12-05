# RoboDojo reset failure transport: CPU probe

`test_failure_transport_integration.py` checks `RoboDojoEnv.reset` with a
dummy VectorEnv, both local and through the actual `_RemoteVectorEnv` and
`RoboDojoProcess` Ray actor. It injects an invalid-state timeout or candidate
failure, verifies the metadata arrives, and uses a separate file to count how
many times reset was called. The Ray cases start a private local Ray session
with no GPUs and stop it on exit. Run this test in its own process: it refuses
to use an already-initialized Ray session.

From the checkout under test, with its Python environment activated:

```bash
export TEST_RLINF_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -p no:cacheprovider \
  tests/unit_tests/robodojo/test_failure_transport_integration.py
```

The existing RLinf CPU test dependencies are required, including Ray, torch,
NumPy, gymnasium, OmegaConf and pytest. The test creates only temporary dummy
Python modules and counter files. It does not load Isaac, a model, checkpoints,
task data or the RoboDojo runtime. Test Python and all Ray workers must be able
to read the same checkout and temporary directory. Run from the checkout root;
the assertion on `TEST_RLINF_ROOT` catches accidentally importing another
checkout. If executing a copy of the test from outside the checkout, use
`pytest -c /dev/null --import-mode=importlib` and set both `TEST_RLINF_ROOT`
and `PYTHONPATH` to the checkout being tested.

At RLinf baseline `efc94b771332db52c7d72f383ae517271de8305c`, the real Ray
candidate case fails this test: a RuntimeError containing the serialized
candidate traceback and `state_invalid=True` is retried eight times. The same
probe against the state-invalid guard passes all four cases. The fake vector
always raises; it does not reproduce or validate actual physics, peer commit,
Kit cleanup, `EnvWorker`, rollout channels, the training driver, or GPU
behavior. Those need separate integration and fault-injection checks.
