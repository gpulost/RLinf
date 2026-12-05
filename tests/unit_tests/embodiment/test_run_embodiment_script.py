"""Check the launcher exit status across its training and logging pipeline."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("python_status", "tee_status", "expected"),
    [(0, 0, 0), (19, 0, 19), (0, 23, 23)],
)
def test_launcher_exit_status(tmp_path, python_status, tee_status, expected):
    src = Path(__file__).resolve().parents[3] / "examples/embodiment"
    entry = tmp_path / "examples/embodiment"
    entry.mkdir(parents=True)
    for script in ("run_embodiment.sh", "sim_env.sh"):
        shutil.copy(src / script, entry)
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/bash\n"
        'echo "Warning from training" >&2\n'
        'printf "%s\\n" "$@" > "$ARGUMENT_LOG"\n'
        'exit "$TRAIN_STATUS"\n'
    )
    python.chmod(0o755)
    if tee_status:
        tee = tmp_path / "tee"
        tee.write_text(f"#!/bin/bash\ncat >/dev/null\nexit {tee_status}\n")
        tee.chmod(0o755)
    argument_log = tmp_path / "args"
    result = subprocess.run(
        [
            "bash", str(entry / "run_embodiment.sh"), "example", "ALOHA",
            "actor.model.model_path=/checkpoint with spaces",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "TRAIN_STATUS": str(python_status),
            "ARGUMENT_LOG": str(argument_log),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected
    assert argument_log.read_text().splitlines()[-1] == "actor.model.model_path=/checkpoint with spaces"
    if not tee_status:
        assert "Warning from training" in result.stdout
        log, = (tmp_path / "logs").glob("*/run_embodiment.log")
        assert "Warning from training" in log.read_text()
