"""Trains the base stage (Swin encoder and decoder) on a Kaggle TPU. Same networks, loss, pictures and settings as train.py.

    python -m salt_jscc.train_tpu --data DATA --out RUN --set steps=600
    python -m salt_jscc.train_tpu --data DATA --out RUN --start EARLIER/model.pt      # a new schedule on trained weights

model.pt has the same form as on a GPU, so the GAN can start from it there. last.pt continues only on
the same number of TPU cores. A TPU compiles the whole step first and again whenever a shape changes: the log therefore
counts the compiles, and that number must stop growing.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time

import torch

from .data import Crops, Pictures, to_float
from .train import FIXED, BaseStage, check, options_for, rate, save


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    return [to_cpu(v) for v in value] if isinstance(value, (list, tuple)) else value


@torch.no_grad()
def clip(parameters, most=1.):
    """Limits the gradient to length 1 and drops it when it is not a number, without asking the TPU for an answer."""
    grads = [p.grad for p in parameters if p.grad is not None]
    length = torch.stack([g.square().sum() for g in grads]).sum().sqrt()
    good, factor = torch.isfinite(length), (most / (length + 1e-6)).clamp(max=1.)
    for g in grads:
        g.copy_(torch.where(good, g * factor, torch.zeros_like(g)))
    return 1. - good.float()


def work(_, data, out, o, resume, hours, start=None):
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as metrics
    import torch_xla.runtime as xr
    sync = getattr(torch_xla, 'sync', xm.mark_step)
    rank, world, device = xr.global_ordinal(), xr.world_size(), xm.xla_device()
    begun, out, data = time.monotonic(), Path(out), Path(data)
    if o['batch'] % world:
        raise SystemExit(f'The batch must divide evenly over {world} TPU cores')
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(o['seed'])                    # every core starts from the same network
    stage = BaseStage(o, device, None if resume else start)
    net, first, spent = stage.nets['main'], 0, 0.
    average, old = copy.deepcopy(net), None
    if resume:
        old = torch.load(resume, map_location='cpu', weights_only=True)
        changed = [k for k in FIXED if k in o and old['options'].get(k) != o[k]]
        if old['stage'] != 'base' or changed or old['world'] != world:
            raise SystemExit(f'Cannot continue this run: {old["world"]} cores, changed settings {changed}')
        net.load_state_dict(old['nets']['main']), average.load_state_dict(old['average'])
        first, spent = old['step'], old['hours']
    net, average = net.to(device).train(), average.to(device).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), torch.tensor(o['lr'], device=device), betas=(.9, .999), weight_decay=1e-4,
                                  foreach=False, capturable=True)
    if old:
        optimizer.load_state_dict(old['optimizers']['main'])
    size = o['batch'] // world
    pictures, validation = Pictures([data / s for s in o['sets']]), Pictures(data / 'validation')
    order = [[(s * world + rank) * size + k for k in range(size)] for s in range(first, o['steps'])]
    loader = torch.utils.data.DataLoader(Crops(pictures, o['crop'], o['seed']), batch_sampler=order, num_workers=o['workers'])

    def log(**row):
        if rank == 0:
            with (out / 'log.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)

    def store(step, finished=False):
        if rank:
            return
        save(out / 'last.pt', {'stage': 'base', 'options': o, 'world': world, 'step': step, 'hours': spent + (time.monotonic() - begun) / 3600,
                               'nets': {'main': to_cpu(net.state_dict())}, 'average': to_cpu(average.state_dict()),
                               'optimizers': {'main': to_cpu(optimizer.state_dict())}})
        salt = stage.finished({'main': average})
        save(out / 'model.pt', {'stage': 'base', 'encoder': salt.base.settings, 'model': salt.state_dict(),
                                'step': step, 'options': o, 'finished': finished})

    log(stage='base', pictures=len(pictures), first_step=first, tpu_cores=world, device=xr.device_type(), options=o)
    sums, clock, saved = {}, time.monotonic(), time.monotonic()
    for step, x in enumerate(loader, first):
        xm.set_rng_state((o['seed'] * 1_000_003 + step) * world + rank, device)
        x, now = to_float(x, device), torch.tensor(rate(o, step), dtype=torch.float32).to(device)
        for g in optimizer.param_groups:
            g['lr'] = now
        with torch.autocast('xla', dtype=torch.bfloat16):
            loss, parts = stage.loss(x, step, rank, {'main': net})
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        xm.reduce_gradients(optimizer)              # averages over the cores
        parts['bad_steps'] = clip(list(net.parameters())) * o['print_every']
        optimizer.step()
        with torch.no_grad():
            new = torch.tensor(1 - min(o['average'], (step + 1) / (step + 10)), dtype=torch.float32).to(device)
            for a, b in zip(average.state_dict().values(), net.state_dict().values()):
                a.add_((b - a) * new)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0) + v.detach().float().nan_to_num(0, 0, 0)
        sync()
        step += 1
        if step % o['print_every'] == 0:
            seen = {k: float(v) / o['print_every'] for k, v in sums.items()}
            took, compiles = time.monotonic() - clock, (metrics.metric_data('CompileTime') or [0])[0]
            log(step=step, **{k: round(v, 4) for k, v in seen.items()}, lr=round(rate(o, step), 8), crops_per_second=round(o['print_every'] * o['batch'] / took, 1),
                hours_left=round((o['steps'] - step) * took / o['print_every'] / 3600, 2), compiles=compiles)
            if seen['bad_steps'] > o['print_every'] / 2:
                raise FloatingPointError(f'Most losses are not a number near step {step}')
            sums = {}
            stop = torch.tensor(float(time.monotonic() - begun > hours * 3600)).to(device)
            stop = float(xm.all_reduce('max', stop)) > 0
            if stop and step < o['steps']:
                store(step)
                log(stopped_at=step, message='Time limit. Continue with --resume last.pt')
                break
            if rank == 0 and time.monotonic() - saved > o['save_minutes'] * 60:
                store(step)
                saved = time.monotonic()
            clock = time.monotonic()
        if step % o['check_every'] == 0 or step == o['steps']:
            if rank == 0:                           # whole pictures have many shapes, so they are checked on the processor
                store(step, step == o['steps'])
                torch.set_num_threads(max(1, os.cpu_count() // 2))
                started = time.monotonic()
                result = check(stage.finished({'main': average}), validation, o, torch.device('cpu'))
                log(step=step, validation=result, check_minutes=round((time.monotonic() - started) / 60, 1))
            xm.rendezvous(f'checked {step}')
            clock = time.monotonic()
        if step == o['steps']:
            log(finished=True, step=step, hours=round(spent + (time.monotonic() - begun) / 3600, 2))
    xm.rendezvous('end')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True), p.add_argument('--out', required=True), p.add_argument('--resume', help='last.pt of a TPU run')
    p.add_argument('--start', help='model.pt of an earlier run with the same networks')
    p.add_argument('--hours', type=float, default=8.), p.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE')
    a = p.parse_args()
    import torch_xla.distributed.xla_multiprocessing as xmp
    xmp.spawn(work, args=(a.data, a.out, options_for('base', a.set), a.resume, a.hours, a.start))


if __name__ == '__main__':
    main()
