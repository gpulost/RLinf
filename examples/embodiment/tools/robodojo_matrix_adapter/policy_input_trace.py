"""Opt-in private observation trace for closed-loop parity diagnostics."""
import os
from pathlib import Path
import numpy as np


def save_policy_input(images, states, instructions, sequence):
    if os.environ.get('SFT80000_TRACE_INPUTS') != '1':
        return None
    root=Path(os.environ['MOCK_OUTPUT']) / 'private-policy-inputs'
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    from multinode_support import process_tag
    path=root/f'input-{process_tag()}-{sequence:05d}.npz'
    # Synchronous write from owned snapshots avoids later producer buffer reuse.
    with path.open('xb') as stream:
        np.savez_compressed(stream,head=np.array(images[0],copy=True),
                            left_wrist=np.array(images[1],copy=True),
                            right_wrist=np.array(images[2],copy=True),
                            states=np.array(states,copy=True),
                            instructions=np.asarray(instructions,dtype=str))
    return str(path)
