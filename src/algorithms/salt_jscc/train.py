"""Trains SALT-JSCC V1 in three stages. Runs on one or two GPUs, stops at a time limit and continues later.

    python -m salt_jscc.train base  --data DATA --out RUN
    python -m salt_jscc.train hyper --data DATA --out RUN --start BASE/model.pt
    python -m salt_jscc.train gan   --data DATA --out RUN --start HYPER/model.pt
    torchrun --nproc_per_node=2 -m salt_jscc.train base --data DATA --out RUN          # both Kaggle GPUs

A GAN started from the base alone uses the true strength of the missing detail as its hint, so it can train while the
hyperprior trains elsewhere. Afterwards train it briefly on the finished hyper stage with --warm GAN/last.pt.

Continue an unfinished run with --resume OLD_RUN/last.pt. Crops, channel and noise depend only on the seed and the
step, so a split run is the same as one long run. Change a setting with, for example, --set steps=1000 lr=1e-4.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from .data import Crops, Pictures, to_float, whole
from .link import channel
from .model import LENGTHS, NO_HINT, Bands, Judge
from .system import Base, Salt, load, missing_strength

COMMON = {'seed': 0, 'crop': 256, 'workers': 2, 'snr_low': 0., 'snr_high': 15., 'fading': False, 'average': .999,
          'warm_up': 1000, 'lr_end': 1e-6, 'check_every': 5000, 'check_pictures': 40, 'save_minutes': 20, 'print_every': 100,
          'odds': [.25, .35, .25, .15]}             # how often each ratio 1/48, 1/24, 1/16, 1/12 is trained
STAGES = {
    'base': {**COMMON, 'steps': 200_000, 'batch': 16, 'lr': 2e-4, 'sets': ['main'],
             'encoder': {}},                         # or {"wavelet": true, "wide": true}
    'hyper': {**COMMON, 'steps': 20_000, 'batch': 16, 'lr': 2e-4, 'sets': ['main']},
    'gan': {**COMMON, 'steps': 100_000, 'batch': 8, 'lr': 1e-4, 'sets': ['main', 'flickr'], 'use_hint': True,
            'looks': 1., 'judge': .05, 'colour': 10., 'obey': .1},
}
FIXED = ('seed', 'crop', 'steps', 'batch', 'lr', 'sets', 'snr_low', 'snr_high', 'fading', 'odds', 'use_hint', 'encoder')


def options_for(stage, changes=()):
    o = copy.deepcopy(STAGES[stage])
    for c in changes:
        key, value = c.split('=', 1)
        if key not in o:
            raise SystemExit(f'Unknown setting {key}. Known: {", ".join(sorted(o))}')
        o[key] = json.loads(value)
    return o


def psnr_loss(picture, x):
    """Minus the average PSNR. Trains on what we measure, so noisy or short messages do not drown the good ones.
    The same loss as HINet and NAFNet (restoration networks) use."""
    return 10 * torch.log10((picture - x).square().mean((1, 2, 3)) + 1e-8).mean()


def psnr(picture, x):
    error = (picture.clamp(0, 1) * 255).round() - (x * 255).round()
    return 10 * torch.log10(255 ** 2 / error.square().mean((1, 2, 3)).clamp_min(1e-10))


def conditions(o, step, rank, count, device, lengths):
    """Random base length and SNR for every picture of the batch."""
    r = random.Random(f'{o["seed"]}:conditions:{step}:{rank}')
    pick = [r.choices(range(4), o['odds'])[0] for _ in range(count)]
    n = [r.choice([list(v.values())[k] for v in lengths]) for k in pick]
    return torch.tensor(n, device=device), torch.tensor([r.uniform(o['snr_low'], o['snr_high']) for _ in range(count)], device=device)


def rate(o, step):
    warm = min(1., (step + 1) / o['warm_up'])
    return warm * (o['lr_end'] + (o['lr'] - o['lr_end']) * (.5 + .5 * math.cos(math.pi * min(1., step / o['steps']))))


def looks_distance(net, device):
    """LPIPS. Trained with the VGG version, reported with the Alex version, so that we do not grade our own homework."""
    import lpips
    return lpips.LPIPS(net=net, verbose=False).to(device).eval().requires_grad_(False)


# ---------------------------------------------------------------- the three stages
class BaseStage:
    def __init__(self, o, device, start):
        self.o, self.device, self.nets = o, device, {'main': Base(o['encoder'])}
        if start:                                   # for example to continue an AWGN base on a fading channel
            self.nets['main'].load_state_dict(load(start).base.state_dict())

    def loss(self, x, step, rank, wrapped):
        n, snr = conditions(self.o, step, rank, len(x), self.device, (LENGTHS, NO_HINT))
        x0, _, _ = wrapped['main'](x, n, snr, self.o['fading'])
        value = psnr_loss(x0, x)
        return value, {'psnr': -value.detach()}

    def finished(self, average):
        salt = Salt(True, 'base', self.o['encoder'])
        salt.base.load_state_dict(average['main'].state_dict())
        return salt


class HyperStage:
    def __init__(self, o, device, start):
        self.o, self.device = o, device
        self.salt, self.bands = load(start, device), Bands().to(device)
        self.nets = {'main': Salt(True, 'hyper').hyperprior}

    def loss(self, x, step, rank, wrapped):
        n, _ = conditions(self.o, step, rank, len(x), self.device, (LENGTHS,))
        with torch.no_grad():
            target, features = missing_strength(self.bands, self.salt.base, x, n), self.salt.base.encoder(x)[1]
        guess = wrapped['main'](x, features, n).float()
        with torch.no_grad():
            h = self.nets['main']
            if torch.isfinite(guess).all():
                h.mean.lerp_(guess.mean((0, 2, 3)), .01), h.std.lerp_(guess.std((0, 2, 3)).clamp_min(.1), .01)
        return (torch.exp((target - guess).clamp(max=10)) + guess).mean(), {'off_by': (guess - target).abs().mean()}

    def finished(self, average):
        salt = Salt(True, 'hyper', self.salt.base.settings)
        salt.base.load_state_dict(self.salt.base.state_dict()), salt.hyperprior.load_state_dict(average['main'].state_dict())
        return salt


class GanStage:
    def __init__(self, o, device, start):
        self.o, self.device = o, device
        self.salt, self.bands = load(start, device), Bands().to(device)
        self.truth = o['use_hint'] and self.salt.hyperprior is None     # hyperprior still in training: use the true strength
        if self.truth:
            self.salt = Salt(True, 'hyper', self.salt.base.settings).to(device).eval().requires_grad_(False)
            self.salt.base.load_state_dict(load(start, device).base.state_dict())
        self.nets = {'main': Salt(o['use_hint'], 'gan').generator, 'judge': Judge()}
        self.looks = looks_distance('vgg', device)

    def loss(self, x, step, rank, wrapped):
        o, s, hint = self.o, self.salt, None
        n, snr = conditions(o, step, rank, len(x), self.device, (LENGTHS if o['use_hint'] else NO_HINT,))
        with torch.no_grad():
            x0, z, features = s.base(x, n, snr, o['fading'])
            if o['use_hint']:
                if self.truth:
                    sent, h = missing_strength(self.bands, s.base, x, n), s.hyperprior
                    if torch.isfinite(sent).all():
                        first = float(h.mean.abs().sum()) == 0
                        h.mean.lerp_(sent.mean((0, 2, 3)), 1. if first else .01), h.std.lerp_(sent.std((0, 2, 3)).clamp_min(.1), 1. if first else .01)
                else:
                    sent = s.hyperprior(x, features, n).float()
                hint = s.hyperprior.from_link(channel(s.hyperprior.to_link(sent), snr, 1., o['fading']), snr)
            shown = hint if hint is not None else x0.new_zeros(len(x), 4, *(k // 16 for k in x.shape[-2:]))
        texture = wrapped['main'](x0, z, hint, snr).float()
        final = x0 + texture
        self.nets['judge'].requires_grad_(False)
        parts = {'looks': self.looks(final * 2 - 1, x * 2 - 1).mean(),
                 'judge': -self.nets['judge'](final, x0, shown).float().mean(),
                 'colour': (F.avg_pool2d(texture, 8)).abs().mean()}
        if hint is not None:
            parts['obey'] = (self.bands(texture) - sent).abs().mean()
        self.nets['judge'].requires_grad_(True)
        self.pair = x, final.detach(), x0, shown
        return sum(o[k] * v for k, v in parts.items()), {k: v.detach() for k, v in parts.items()}

    def judge_loss(self, wrapped):
        x, final, x0, shown = self.pair
        real, made = wrapped['judge'](torch.cat([x, final]), x0.repeat(2, 1, 1, 1), shown.repeat(2, 1, 1, 1)).float().chunk(2)
        return F.relu(1 - real).mean() + F.relu(1 + made).mean()

    def finished(self, average):
        salt = Salt(self.o['use_hint'], 'gan', self.salt.base.settings)
        salt.base.load_state_dict(self.salt.base.state_dict()), salt.generator.load_state_dict(average['main'].state_dict())
        if salt.hyperprior is not None:
            salt.hyperprior.load_state_dict(self.salt.hyperprior.state_dict())
        return salt


KINDS = {'base': BaseStage, 'hyper': HyperStage, 'gan': GanStage}


@torch.no_grad()
def check(salt, pictures, o, device, distance=None):
    """Validation pictures (never Kodak): faithful PSNR per ratio at 10 dB and at 1/24 for other SNRs, looks if there is a GAN."""
    salt, bands, rows = salt.to(device).eval(), Bands().to(device), {}
    note = lambda k, v: rows.setdefault(k, []).append(float(v))
    for i, (_, x) in enumerate(whole(pictures, o['check_pictures'])):
        x = to_float(x, device)
        for ratio, snr in [(r, 10) for r in LENGTHS] + [(24, 1), (24, 4), (24, 13)]:
            n, s = (torch.tensor([v], device=device) for v in ((LENGTHS if salt.use_hint else NO_HINT)[ratio], float(snr)))
            with torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
                out = salt(x, n, s, fading=o['fading'], generator=torch.Generator(device).manual_seed(i))
                if 'hint' in out and snr == 10:
                    note(f'hint_off_by_1/{ratio}', (out['hint'] - missing_strength(bands, salt.base, x, n)).abs().mean())
            note(f'faithful_1/{ratio}_{snr}dB', psnr(out['faithful'], x))
            if 'final' in out and snr == 10:
                note(f'final_1/{ratio}_{snr}dB', psnr(out['final'], x))
                if distance is not None:
                    for k in ('faithful', 'final'):
                        note(f'{k}_lpips_1/{ratio}', distance(out[k].clamp(0, 1) * 2 - 1, x * 2 - 1))
    return {k: round(sum(v) / len(v), 4) for k, v in rows.items()}


def save(path, value):
    part = Path(path).with_suffix('.part')
    torch.save(value, part)
    part.replace(path)


def train(stage, data, out, o, start=None, resume=None, hours=10.5, warm=None):
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    gpu, begun, out = torch.cuda.is_available(), time.monotonic(), Path(out)
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))) if gpu else torch.device('cpu')
    if world > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group('nccl' if gpu else 'gloo')
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.benchmark = True
    if o['batch'] % world:
        raise SystemExit('The batch must divide evenly over the GPUs')
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(o['seed'])
    work = KINDS[stage](o, device, start)
    nets = {k: m.to(device).train() for k, m in work.nets.items()}
    average = {'main': copy.deepcopy(nets['main']).eval().requires_grad_(False)}
    wrapped = {k: nn.parallel.DistributedDataParallel(m, device_ids=[device.index] if gpu else None) if world > 1 else m
               for k, m in nets.items()}
    betas = (.5, .9) if stage == 'gan' else (.9, .999)
    optimizers = {k: torch.optim.AdamW(m.parameters(), o['lr'], betas=betas, weight_decay=1e-4) for k, m in nets.items()}
    scalers = {k: torch.amp.GradScaler('cuda', enabled=gpu) for k in nets}
    first, spent = 0, 0.
    if warm and not resume:                         # networks from an earlier run, for example trained on an older base
        old = torch.load(warm, map_location='cpu', weights_only=True)
        if old['stage'] != stage:
            raise SystemExit(f'--warm is a {old["stage"]} run, not {stage}')
        for k in nets:
            nets[k].load_state_dict(old['nets'][k])
        nets['main'].load_state_dict(old['average']), average['main'].load_state_dict(old['average'])
        del old
    if resume:
        old = torch.load(resume, map_location='cpu', weights_only=True)
        changed = [k for k in FIXED if k in o and old['options'].get(k) != o[k]]
        if old['stage'] != stage or changed or old['world'] != world:
            raise SystemExit(f'Cannot continue this run: stage {old["stage"]}, {old["world"]} GPU(s), changed settings {changed}')
        for k in nets:
            nets[k].load_state_dict(old['nets'][k]), optimizers[k].load_state_dict(old['optimizers'][k]), scalers[k].load_state_dict(old['scalers'][k])
        average['main'].load_state_dict(old['average'])
        first, spent = old['step'], old['hours']
    data, size = Path(data), o['batch'] // world
    pictures, validation = Pictures([data / s for s in o['sets']]), Pictures(data / 'validation')
    order = [[(s * world + rank) * size + k for k in range(size)] for s in range(first, o['steps'])]
    loader = torch.utils.data.DataLoader(Crops(pictures, o['crop'], o['seed']), batch_sampler=order, num_workers=o['workers'], pin_memory=gpu)
    distance = looks_distance('alex', device) if stage == 'gan' and rank == 0 else None

    def log(**row):
        if rank == 0:
            with (out / 'log.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)

    def store(step, finished=False):
        if rank:
            return
        save(out / 'last.pt', {'stage': stage, 'options': o, 'world': world, 'step': step, 'hours': spent + (time.monotonic() - begun) / 3600,
                               'nets': {k: m.state_dict() for k, m in nets.items()}, 'average': average['main'].state_dict(),
                               'optimizers': {k: v.state_dict() for k, v in optimizers.items()}, 'scalers': {k: v.state_dict() for k, v in scalers.items()}})
        salt = work.finished(average)
        save(out / 'model.pt', {'stage': stage, 'use_hint': salt.use_hint, 'encoder': salt.base.settings, 'model': salt.state_dict(), 'step': step, 'options': o, 'finished': finished})

    def improve(name, loss):
        optimizers[name].zero_grad(set_to_none=True)
        scalers[name].scale(loss).backward()
        scalers[name].unscale_(optimizers[name])
        nn.utils.clip_grad_norm_(nets[name].parameters(), 1.)
        scalers[name].step(optimizers[name])
        scalers[name].update()

    log(stage=stage, pictures=len(pictures), first_step=first, gpus=world if gpu else 0, device=torch.cuda.get_device_name() if gpu else 'cpu', options=o)
    sums, clock, saved, step, bad = {}, time.monotonic(), time.monotonic(), first, 0
    for step, x in enumerate(loader, first):
        torch.manual_seed((o['seed'] * 1_000_003 + step) * world + rank)
        x = to_float(x, device)
        for opt in optimizers.values():
            for g in opt.param_groups:
                g['lr'] = rate(o, step)
        with torch.autocast(device.type, torch.float16, enabled=gpu):
            loss, parts = work.loss(x, step, rank, wrapped)
        bad = 0 if torch.isfinite(loss) else bad + 1
        if bad > (50 if gpu else 0):                # on a GPU the scaler skips a single bad step by itself
            raise FloatingPointError(f'The loss is not a number at step {step}. Continue from last.pt with a smaller lr')
        improve('main', loss)
        if 'judge' in nets:
            with torch.autocast(device.type, torch.float16, enabled=gpu):
                loss = work.judge_loss(wrapped)
            improve('judge', loss)
            parts['judge_loss'] = loss.detach()
        with torch.no_grad():
            keep_old = min(o['average'], (step + 1) / (step + 10))
            for a, b in zip(average['main'].state_dict().values(), nets['main'].state_dict().values()):
                a.lerp_(b, 1 - keep_old)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0) + v.detach().nan_to_num(0, 0, 0)
        step += 1
        if step % o['print_every'] == 0:
            took = time.monotonic() - clock
            log(step=step, **{k: round(float(v) / o['print_every'], 4) for k, v in sums.items()}, lr=round(rate(o, step), 8),
                crops_per_second=round(o['print_every'] * o['batch'] / took, 1), hours_left=round((o['steps'] - step) * took / o['print_every'] / 3600, 2),
                **({'gpu_memory_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)} if gpu else {}))
            sums = {}
            stop = torch.tensor(float(time.monotonic() - begun > hours * 3600), device=device)
            if world > 1:
                torch.distributed.broadcast(stop, 0)
            if stop and step < o['steps']:
                store(step)
                log(stopped_at=step, message='Time limit. Continue with --resume last.pt')
                break
            if rank == 0 and time.monotonic() - saved > o['save_minutes'] * 60:
                store(step)
                saved = time.monotonic()
            clock = time.monotonic()
        if step % o['check_every'] == 0 or step == o['steps']:
            if rank == 0:
                log(step=step, validation=check(work.finished(average), validation, o, device, distance))
            if world > 1:
                torch.distributed.barrier()
            clock = time.monotonic()
        if step == o['steps']:
            store(step, True)
            log(finished=True, step=step, hours=round(spent + (time.monotonic() - begun) / 3600, 2))
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return step


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=KINDS)
    p.add_argument('--data', required=True), p.add_argument('--out', required=True)
    p.add_argument('--start', help='model.pt of the stage before'), p.add_argument('--resume', help='last.pt of the same stage')
    p.add_argument('--warm', help='last.pt of an earlier run of this stage: start from its networks, with a new schedule')
    p.add_argument('--hours', type=float, default=10.5), p.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE')
    a = p.parse_args()
    if a.stage != 'base' and not a.start:
        p.error('--start is needed: the hyper stage starts from the base, the GAN from the hyper stage or the base')
    train(a.stage, a.data, a.out, options_for(a.stage, a.set), a.start, a.resume, a.hours, a.warm)


if __name__ == '__main__':
    main()
