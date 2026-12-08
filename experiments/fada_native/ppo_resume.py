"""Atomic PPO recovery journal and exact-runtime continuation checks."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import tempfile

import mujoco
import numpy as np
import torch

RESUME_SCHEMA = 't1-ppo-resume-v1'


def atomic_write(path, writer):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def atomic_json(path, value):
    atomic_write(path, lambda stream: stream.write(json.dumps(value, indent=2).encode()))


def atomic_torch(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream))


@contextmanager
def training_lock(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.train.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another PPO trainer holds this output directory') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def runtime_signature(device):
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root/'genedynamics').rglob('*.py')) + [
        Path(__file__), Path(__file__).with_name('ppo_teacher.py')]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return dict(code_sha256=digest.hexdigest(), python=platform.python_version(),
        system=platform.system(), machine=platform.machine(), numpy=np.__version__,
        torch=str(torch.__version__), mujoco=mujoco.__version__, cuda=torch.version.cuda,
        device=str(torch.device(device)),
        gpu=torch.cuda.get_device_name(device) if torch.device(device).type=='cuda' else None,
        threads=torch.get_num_threads(), deterministic=torch.are_deterministic_algorithms_enabled(),
        matmul_precision=torch.get_float32_matmul_precision(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark)


def rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.device(device).type=='cuda' else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def read_resume(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('resume_schema') != RESUME_SCHEMA:
        raise ValueError('exact resume needs resume.pt; legacy/inference checkpoints lack environment and RNG state')
    return state


def validate_resume(state, cfg, signature, output, resume):
    if Path(resume).resolve() != (Path(output)/'resume.pt').resolve():
        raise ValueError('resume must use the run directory latest resume.pt (copy the entire run to relocate)')
    old = state['checkpoint']['config']
    legacy_defaults = dict(reward_version='legacy_v1', minibatch_order='legacy_reshuffle', box_collision_mode='analytic')
    changed = [k for k,v in cfg.items() if k!='iterations' and v!=old.get(k, legacy_defaults.get(k))]
    if changed:
        raise ValueError('resume configuration differs: ' + ', '.join(changed))
    if cfg['iterations'] < old['iterations'] or cfg['iterations'] <= state['checkpoint']['iteration']:
        raise ValueError('iterations is the total target; must not shrink the budget and must exceed the saved iteration')
    if signature != state['runtime']:
        changed = [k for k in signature if signature[k]!=state['runtime'].get(k)]
        raise ValueError('exact resume runtime/code differs: ' + ', '.join(changed))
    for row in state['manifest']['checkpoints']:
        data = (Path(output)/row['path']).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('committed PPO checkpoint checksum differs: '+row['path'])
    metrics = Path(output)/'metrics.jsonl'
    data = metrics.read_bytes() if metrics.exists() else b''
    size = state['metrics_bytes']
    if len(data)<size or hashlib.sha256(data[:size]).hexdigest()!=state['metrics_sha256']:
        raise ValueError('committed metrics prefix differs')
    return data[:size]  # discard only uncommitted iterations after an interruption
