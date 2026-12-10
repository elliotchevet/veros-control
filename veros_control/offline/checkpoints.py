"""Publish ocean state and partial-day accumulator as one checkpoint generation."""
import json
from pathlib import Path
import shutil
import numpy as np


def save_checkpoint(directory, arrays, recorder, online_arrays=None):
    root=Path(directory); hour=recorder.hour
    name=f'checkpoint_{hour:08d}'
    final=root/name; staging=root/(name+'.tmp')
    if final.exists(): return  # Already saved this completed timestep.
    if staging.exists():shutil.rmtree(staging)
    staging.mkdir()
    np.savez(staging/'state.npz',**arrays)
    recorder.checkpoint(staging/'accumulator.npz')
    if online_arrays is not None:
        if int(online_arrays['hour']) != hour:raise ValueError('Online checkpoint clock mismatch')
        np.savez(staging/'online.npz',**online_arrays)
    staging.rename(final)
    pointer=root/'checkpoint.json';previous=json.loads(pointer.read_text()) if pointer.exists() else None
    tmp=root/'checkpoint.tmp.json'
    tmp.write_text(json.dumps({'hour':hour,'directory':name}))
    tmp.replace(pointer)
    # Retain the current and previous published generations; never remove input data.
    keep={name,previous['directory'] if previous else name}
    for path in root.glob('checkpoint_*'):
        if path.is_dir() and path.name not in keep and not path.name.endswith('.tmp'):
            shutil.rmtree(path)


def resolve_checkpoint(directory):
    root=Path(directory);pointer=json.loads((root/'checkpoint.json').read_text())
    path=root/pointer['directory']
    if path.parent!=root or not path.is_dir():raise ValueError('Invalid checkpoint path')
    with np.load(path/'accumulator.npz',allow_pickle=False) as z:
        if int(z['hour'])!=pointer['hour']:raise ValueError('Checkpoint clock mismatch')
    return path
