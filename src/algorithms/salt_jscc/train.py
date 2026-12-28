"""Trains SALT-JSCC in stages, on one or two GPUs. A stage starts from the model.pt of the stage before.

    python -m salt_jscc.train base  --data DATA --out RUN
    python -m salt_jscc.train gan   --data DATA --out RUN --start BASE/model.pt
    python -m salt_jscc.train joint --data DATA --out RUN --start BASE/model.pt --warm GAN/last.pt

gan leaves the Swin untouched. joint trains the Swin and the GAN together, so that the encoder learns to send what the
final picture needs; the PSNR of the faithful picture holds it back. --warm takes only the GAN of an earlier run.

Two GPUs: python -m torch.distributed.run --standalone --nproc_per_node=2 -m salt_jscc.train base ...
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
from .light import block_error
from .model import LENGTHS, MOST, Judge
from .system import Base, Salt, grow, load

COMMON = {'seed': 0, 'crop': 256, 'workers': 2, 'snr_low': -6., 'snr_high': 20., 'snr_error': 3., 'fading': False, 'average': .999,
          'warm_up': 1000, 'lr_end': 1e-6, 'check_every': 5000, 'check_pictures': 40, 'save_minutes': 20, 'print_every': 100,
          'odds': [.25, .35, .25, .15]}             # how often each ratio 1/48, 1/24, 1/16, 1/12 is trained
STAGES = {
    'base': {**COMMON, 'steps': 200_000, 'batch': 16, 'lr': 2e-4, 'sets': ['main'], 'detail': 0.,      # detail: weight of the probe loss, which asks the encoder to keep detail
             'encoder': {'wavelet': True, 'even': True, 'robust': True}},
    'gan': {**COMMON, 'steps': 30_000, 'batch': 8, 'lr': 1e-4, 'sets': ['main', 'flickr'],
            'looks': 1., 'judge': .05, 'colour': 10., 'meaning': 0.},    # meaning: weight of the DINOv2 loss
}
STAGES['joint'] = {**STAGES['gan'], 'lr': 5e-5, 'faithful': .03, 'swin_lr': .2}     # weight of x0's PSNR; the Swin learns more slowly
FIXED = ('seed', 'crop', 'steps', 'batch', 'lr', 'sets', 'snr_low', 'snr_high', 'snr_error', 'fading', 'odds', 'encoder')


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


def conditions(o, step, rank, count, device):
    """For every picture of the batch: a random length, a random SNR and the slightly wrong SNR that both sides are told."""
    r = random.Random(f'{o["seed"]}:conditions:{step}:{rank}')
    n = [r.choices(list(LENGTHS.values()), o['odds'])[0] for _ in range(count)]
    snr = [r.uniform(o['snr_low'], o['snr_high']) for _ in range(count)]
    told = [s + r.uniform(-o['snr_error'], o['snr_error']) for s in snr]
    return tuple(torch.tensor(v, device=device) for v in (n, snr, told))


def rate(o, step):
    warm = min(1., (step + 1) / o['warm_up'])
    return warm * (o['lr_end'] + (o['lr'] - o['lr_end']) * (.5 + .5 * math.cos(math.pi * min(1., step / o['steps']))))


def looks_distance(net, device):
    """LPIPS. Trained with the VGG version, reported with the Alex version, so that we do not grade our own homework."""
    import lpips
    return lpips.LPIPS(net=net, verbose=False).to(device).eval().requires_grad_(False)


class Meaning(nn.Module):
    """How differently DINOv2 (2304.07193) describes two pictures: 1 - cosine similarity, averaged over the patches.

    DINOv2 is a vision transformer that gives every 14x14 patch a list of numbers. The middle layer keeps more detail,
    the last one says more about what is there. It is frozen and only used in training.
    """

    def __init__(self, device, network=None):
        super().__init__()
        if network is None:
            import timm
            network = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True)
        self.network = network.to(device).eval().requires_grad_(False)
        self.register_buffer('mean', torch.tensor([.485, .456, .406], device=device).view(3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225], device=device).view(3, 1, 1))

    def describe(self, x):
        size = [n // 14 * 14 for n in x.shape[-2:]]
        x = (F.interpolate(x, size, mode='bilinear', antialias=True) - self.mean) / self.std
        return self.network.forward_intermediates(x, indices=[5, 11], intermediates_only=True)

    def forward(self, picture, x):
        with torch.no_grad():
            real = self.describe(x)
        return sum((1 - F.cosine_similarity(a.float(), b.float(), dim=1)).mean() for a, b in zip(self.describe(picture), real)) / len(real)


# ---------------------------------------------------------------- the stages
class BaseStage:
    def __init__(self, o, device, start):
        self.o, self.device, self.nets = o, device, {'main': Base(o['encoder'])}
        if o['detail']:
            self.nets['main'].probe = nn.Conv2d(MOST, 768, 1)
        if start:                                   # for example to continue an AWGN base on a fading channel
            grow(self.nets['main'], load(start).base)       # or to add RobustMod to a trained Swin

    def loss(self, x, step, rank, wrapped):
        n, snr, told = conditions(self.o, step, rank, len(x), self.device)
        x0, _ = wrapped['main'](x, n, snr, self.o['fading'], told=told)
        value = psnr_loss(x0, x)
        parts = {'psnr': -value.detach()}
        if self.o['detail']:
            probe = psnr_loss(self.nets['main'].guess, x)
            value, parts['probe_psnr'] = value + self.o['detail'] * probe, -probe.detach()
        if self.nets['main'].planner is not None:   # the map learns to guess the error that really came out
            miss = (self.nets['main'].guess - block_error(x0.detach(), x)).square().mean()
            value, parts['map_miss'] = value + .1 * miss, miss.detach()
        return value, parts

    def groups(self, o):
        return None

    def finished(self, average):
        salt = Salt('base', self.o['encoder'])
        salt.base.load_state_dict({k: v for k, v in average['main'].state_dict().items() if not k.startswith('probe.')})
        return salt


class GanStage:
    """gan: only the generator learns. joint: the Swin learns with it."""

    def __init__(self, o, device, start):
        self.o, self.device, self.joint = o, device, 'faithful' in o
        before = load(start).base
        salt = Salt('gan', before.settings)
        salt.base.load_state_dict(before.state_dict()), salt.base.requires_grad_(self.joint)
        if before.settings.get('even'):
            salt.base.encoder.even.frozen = True
        self.nets = {'main': salt, 'judge': Judge()}
        self.looks, self.meaning = looks_distance('vgg', device), Meaning(device) if o['meaning'] else None

    def groups(self, o):
        salt = self.nets['main']
        return [{'params': salt.generator.parameters()}] + ([{'params': salt.base.parameters(), 'share': o['swin_lr']}] if self.joint else [])

    def loss(self, x, step, rank, wrapped):
        o = self.o
        n, snr, told = conditions(o, step, rank, len(x), self.device)
        out = wrapped['main'](x, n, snr, fading=o['fading'], told=told)
        x0, final = out['faithful'], out['final']
        self.nets['judge'].requires_grad_(False)
        parts = {'looks': self.looks(final * 2 - 1, x * 2 - 1).mean(),
                 'judge': -self.nets['judge'](final, x0).float().mean(),
                 'colour': F.avg_pool2d(out['texture'], 8).abs().mean()}
        if self.meaning:
            parts['meaning'] = self.meaning(final, x)
        if self.joint:
            parts['faithful'] = psnr_loss(x0, x)
        self.nets['judge'].requires_grad_(True)
        self.pair = x, final.detach(), x0.detach()
        return sum(o[k] * v for k, v in parts.items()), {k: v.detach() for k, v in parts.items()}

    def judge_loss(self, wrapped):
        x, final, x0 = self.pair
        real, made = wrapped['judge'](torch.cat([x, final]), x0.repeat(2, 1, 1, 1)).float().chunk(2)
        return F.relu(1 - real).mean() + F.relu(1 + made).mean()

    def finished(self, average):
        return average['main']


KINDS = {'base': BaseStage, 'gan': GanStage, 'joint': GanStage}


@torch.no_grad()
def check(salt, pictures, o, device, distance=None):
    """Validation pictures (never Kodak): faithful PSNR per ratio at 10 dB and at 1/24 for other SNRs, looks if there is a GAN."""
    salt, rows = salt.to(device).eval(), {}
    note = lambda k, v: rows.setdefault(k, []).append(float(v))
    for i, (_, x) in enumerate(whole(pictures, o['check_pictures'])):
        x = to_float(x, device)
        for ratio, snr in [(r, 10) for r in LENGTHS] + [(24, 1), (24, 4), (24, 13)]:
            n, s = (torch.tensor([v], device=device) for v in (LENGTHS[ratio], float(snr)))
            with torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
                out = salt(x, n, s, fading=o['fading'], generator=torch.Generator(device).manual_seed(i))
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


def train(stage, data, out, o, start=None, resume=None, hours=10.5, warm=None, until=None):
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
    nets = {k: m.to(device).train() for k, m in work.nets.items()}      # the Swin's EvenPower stays fixed after the base stage
    average = {'main': copy.deepcopy(nets['main']).eval().requires_grad_(False)}
    wrapped = {k: nn.parallel.DistributedDataParallel(m, device_ids=[device.index] if gpu else None,
                                                       find_unused_parameters=bool(o.get('encoder', {}).get('super'))) if world > 1 else m
               for k, m in nets.items()}
    betas = (.9, .999) if stage == 'base' else (.5, .9)
    groups = {'main': work.groups(o)}
    optimizers = {k: torch.optim.AdamW(groups.get(k) or m.parameters(), o['lr'], betas=betas, weight_decay=1e-4) for k, m in nets.items()}
    scalers = {k: torch.amp.GradScaler('cuda', enabled=gpu) for k in nets}
    first, spent = 0, 0.
    if warm and not resume:                         # only the GAN of an earlier run: the Swin comes from --start
        old = torch.load(warm, map_location='cpu', weights_only=True)
        if stage == 'base' or old['stage'] == 'base':
            raise SystemExit('--warm takes a GAN run, for the gan or joint stage')
        texture = {k.removeprefix('generator.'): v for k, v in old['average'].items() if k.startswith('generator.')}
        nets['main'].generator.load_state_dict(texture), average['main'].generator.load_state_dict(texture)
        nets['judge'].load_state_dict(old['nets']['judge'])
        del old, texture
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
    distance = looks_distance('alex', device) if stage != 'base' and rank == 0 else None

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
        save(out / 'model.pt', {'stage': stage, 'encoder': salt.base.settings, 'model': salt.state_dict(), 'step': step, 'options': o, 'finished': finished})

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
                g['lr'] = rate(o, step) * g.get('share', 1.)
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
        if step == until and step < o['steps']:        # the architecture search looks here and may continue later
            store(step)
            break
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
    p.add_argument('--until', type=int, help='pause at this step, without changing the schedule')
    p.add_argument('--hours', type=float, default=10.5), p.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE')
    a = p.parse_args()
    if a.stage != 'base' and not a.start:
        p.error('--start is needed: the model.pt of the base stage')
    train(a.stage, a.data, a.out, options_for(a.stage, a.set), a.start, a.resume, a.hours, a.warm, a.until)


if __name__ == '__main__':
    main()
