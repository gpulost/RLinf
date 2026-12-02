# Copyright 2026 The RLinf Authors.

"""Exercise the sourced launcher contract through actual child process execs."""
import os
import shlex
from pathlib import Path
import subprocess
import sys

SCRIPT=Path(__file__).with_name('allocator_env.sh')


def shell(extra,command='configure_sft80000_allocator; printf "%s|%s" "${MALLOC_ARENA_MAX-unset}" "${ROBODOJO_EXPECT_MALLOC_ARENA_MAX-unset}"'):
    env=os.environ.copy()
    for key in ('SFT80000_MALLOC_ARENA_MAX','MALLOC_ARENA_MAX','ROBODOJO_EXPECT_MALLOC_ARENA_MAX'):
        env.pop(key,None)
    env.update(extra)
    return subprocess.run(['bash','-c',f'set -e; source "$1"; {command}','--',str(SCRIPT)],
                          env=env,capture_output=True,text=True)


def test_default_and_validation():
    assert shell({}).stdout=='unset|unset'
    assert shell({'MALLOC_ARENA_MAX':'4'}).stdout=='4|unset'
    assert shell({'SFT80000_MALLOC_ARENA_MAX':'2'}).stdout=='2|2'
    assert shell({'SFT80000_MALLOC_ARENA_MAX':'0'}).returncode != 0
    assert shell({'SFT80000_MALLOC_ARENA_MAX':'2','MALLOC_ARENA_MAX':'4'}).returncode != 0


def test_nested_exec_inherits_requested_value():
    # The World and candidate both use spawned interpreter processes. Inspect
    # the original exec environment in a nested child, not only os.environ.
    code=('import os,subprocess,sys; '
          'c="import pathlib; print([x for x in pathlib.Path(\'/proc/self/environ\').read_bytes().split(bytes([0])) if x.startswith(b\'MALLOC_ARENA_MAX=\')][0].decode())"; '
          'subprocess.run([sys.executable,"-c",c],check=True)')
    result=shell({'SFT80000_MALLOC_ARENA_MAX':'2'},
                 f'configure_sft80000_allocator; {shlex.quote(sys.executable)} -c {shlex.quote(code)}')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'MALLOC_ARENA_MAX=2'
