"""A small hardware search for the encoder: train light designs briefly, keep the better half, train those longer.

    python -m salt_jscc.search --data DATA --out RUN

The method is successive halving (1502.07943). Decoder, pictures, noise and schedule are the same for every design.
No design may need more work than today's, which always stays in as the control. Rule, fixed before the first run:
VALUE = SCORE (mean validation PSNR over the four ratios, 10 dB) - 0.005 dB for every millisecond that one processor core
needs for a 512x768 picture. The highest VALUE in the last round wins, so a design may lose 0.05 dB for every 10 ms it saves.
The time is measured on this machine. It only stands in for a phone: test the winner on a real one, in 8 bits.
One design runs on one GPU, so two GPUs train two designs at a time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

import torch

from .model import LENGTHS, Encoder, cost

BASE = {'wavelet': True, 'even': True, 'robust': True}
PRICE = .005                                        # dB that one millisecond on one processor core is worth
DESIGNS = {
    'control': {},
    'no_even_power': {'even': False},               # two that ask whether a part of the design is worth having
    'no_robust_mod': {'robust': False},
    'light': {'widths': [32, 64, 160]},
    'light_conv': {'widths': [32, 64, 160], 'blocks': 4, 'swin': False},
    'small': {'widths': [32, 64, 128]},
    'patch': {'widths': [160]},                     # one width: all the work on 16x16 patches
    'patch_deep': {'widths': [160], 'blocks': 4},
}
ROUNDS = ((5000, 8), (10000, 4), (20000, 3))        # train until this step, with this many designs


def weight(design):
    return cost(Encoder(**{**BASE, **design}).eval(), torch.rand(1, 3, 512, 768), torch.tensor([64]), torch.tensor([10.]))


@torch.inference_mode()
def milliseconds(designs, rounds=7, size=(512, 768)):
    """Middle of several timings of one picture on one core, taking turns so that a slow moment hits every design."""
    threads, x, at = torch.get_num_threads(), torch.rand(1, 3, *size), (torch.tensor([64]), torch.tensor([10.]))
    torch.set_num_threads(1)
    nets, times = {k: Encoder(**{**BASE, **d}).eval() for k, d in designs.items()}, {k: [] for k in designs}
    for _ in range(rounds + 1):
        for k, net in nets.items():
            start = time.perf_counter()
            net(x, *at)
            times[k].append(1000 * (time.perf_counter() - start))
    torch.set_num_threads(threads)
    return {k: round(sorted(v[1:])[rounds // 2], 1) for k, v in times.items()}


def score(folder, step):
    rows = [json.loads(line) for line in (folder / 'log.jsonl').read_text().splitlines()]
    v = next(r['validation'] for r in reversed(rows) if 'validation' in r and r['step'] == step)
    return sum(v[f'faithful_1/{r}_10dB'] for r in LENGTHS) / len(LENGTHS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True), p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=json.loads, default=ROUNDS), p.add_argument('--hours', type=float, default=7.)
    p.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE')
    a = p.parse_args(argv)
    begun, table = time.monotonic(), {}
    heavy = {k: round(weight(d), 2) for k, d in DESIGNS.items()}
    assert max(heavy.values()) <= heavy['control'], heavy
    slow = milliseconds(DESIGNS)
    print('G multiply-adds:', heavy, '\nmilliseconds on one core:', slow, flush=True)
    value = lambda name, step: table[name][step] - PRICE * slow[name]
    free = queue.Queue()
    for gpu in range(max(1, torch.cuda.device_count())):
        free.put(gpu)

    def train(name, until):
        gpu, folder = free.get(), a.out / name
        try:
            left = a.hours - (time.monotonic() - begun) / 3600
            command = [sys.executable, '-m', 'salt_jscc.train', 'base', '--data', a.data, '--out', folder, '--until', until, '--hours', max(left, 0)]
            if (folder / 'last.pt').exists():
                command += ['--resume', folder / 'last.pt']
            settings = ['steps=100000', *a.set, 'encoder=' + json.dumps({**BASE, **DESIGNS[name]})]
            with (a.out / f'{name}.txt').open('a') as f:
                subprocess.run([str(c) for c in (*command, '--set', *settings)], check=True, stdout=f, stderr=subprocess.STDOUT,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
            table.setdefault(name, {'G': heavy[name], 'ms': slow[name]})[until] = result = round(score(folder, until), 3)
            print(f'{name}: step {until}, SCORE {result} dB, {(time.monotonic() - begun) / 3600:.2f} h', flush=True)
        except Exception as error:                  # one broken design must not stop the others
            print(f'{name} stopped: {error!r}', (a.out / f'{name}.txt').read_text()[-1500:], flush=True)
        finally:
            free.put(gpu)

    names, last = list(DESIGNS), None
    a.out.mkdir(parents=True, exist_ok=True)
    for until, count in a.rounds:
        if last:
            names = sorted((n for n in names if last in table.get(n, {})), key=lambda n: -value(n, last))
            names = [n for n in names if n != 'control'][:count - 1] + ['control']
        with ThreadPoolExecutor(free.qsize()) as pool:
            list(pool.map(lambda n: train(n, until), names))
        (a.out / 'search.json').write_text(json.dumps(table, indent=1))
        last = until
    done = {n: round(value(n, last), 3) for n, r in table.items() if last in r}
    if 'control' not in done:
        return print('NO DECISION: the control did not finish the last round', table)
    best = max(done, key=done.get)
    print(json.dumps(table, indent=1), '\nVALUE:', done, f'\nBEST DESIGN: {best}', json.dumps({**BASE, **DESIGNS[best]}), flush=True)
    return best


if __name__ == '__main__':
    main()
