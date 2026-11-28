"""Exact replay evidence for short rehearsals."""
import hashlib
import json
import numpy as np
import torch
import torch.distributed as dist


def checksum(state):
    h = hashlib.blake2b(digest_size=8)

    def visit(value):
        if torch.is_tensor(value):
            h.update(str((value.dtype, tuple(value.shape))).encode())
            h.update(value.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
        elif isinstance(value, np.ndarray):
            visit(torch.from_numpy(value))
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                visit(key)
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        else:
            h.update(repr(value).encode())
        h.update(b"\x00")

    visit(state)
    return h.hexdigest()


def gather(value):
    if not dist.is_initialized():
        return [value]
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def write(path, step, **fields):
    if not dist.is_initialized() or dist.get_rank() == 0:
        with open(path, "a") as out:
            out.write(json.dumps(dict(step=step, **fields)) + "\n")

def batch_update(h, x, y):
    for ids in (x, y):
        h.update(ids.detach().contiguous().cpu().numpy())


def state_record(model, optimizer, loader):
    return dict(model=checksum(model.state_dict()), optim=checksum(optimizer.state_dict()),
                loader=checksum(loader))

def verify_restore(record, saved, step):
    if gather(record) != saved:
        raise ValueError(f"restored state differs at {step}")
