"""A small architecture search for the encoder: train many designs briefly, keep the better half, train those longer.

    python -m salt_jscc.search --data DATA --out RUN

The method is successive halving (1502.07943). Decoder, pictures, noise and schedule are the same for every design.
Today's design always stays in as the control. Rule, fixed before the first run: another design replaces it only if its
SCORE (mean validation PSNR over the four ratios, 10 dB) is at least 0.1 dB better in the last round.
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

BASE = {'wavelet': True, 'even': True, 'mod': True}
LIMIT = 3.6                                         # G multiply-adds for a 512x768 picture; today 2.07
DESIGNS = {
    'control': {},
    'deep': {'blocks': 6},
    'wide_late': {'widths': [48, 96, 256]},
    'middle': {'widths': [48, 96, 192], 'blocks': 4},
    'light_early': {'widths': [32, 64, 256], 'blocks': 3},
    'light_early_deep': {'widths': [32, 64, 160], 'blocks': 8},
    'strong_early': {'widths': [64, 128, 160]},
    'no_attention': {'blocks': 6, 'swin': False},
}
ROUNDS = ((5000, 8), (10000, 4), (20000, 3))        # train until this step, with this many designs


def weight(design):
    return cost(Encoder(**BASE, **design).eval(), torch.rand(1, 3, 512, 768), torch.tensor([64]), torch.tensor([10.]))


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
    print('G multiply-adds:', heavy, flush=True)
    assert max(heavy.values()) <= LIMIT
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
            table.setdefault(name, {'G': heavy[name]})[until] = result = round(score(folder, until), 3)
            print(f'{name}: step {until}, SCORE {result} dB, {(time.monotonic() - begun) / 3600:.2f} h', flush=True)
        except Exception as error:                  # one broken design must not stop the others
            print(f'{name} stopped: {error!r}', (a.out / f'{name}.txt').read_text()[-1500:], flush=True)
        finally:
            free.put(gpu)

    names, last = list(DESIGNS), None
    a.out.mkdir(parents=True, exist_ok=True)
    for until, count in a.rounds:
        if last:
            names = sorted((n for n in names if last in table.get(n, {})), key=lambda n: -table[n][last])
            names = [n for n in names if n != 'control'][:count - 1] + ['control']
        with ThreadPoolExecutor(free.qsize()) as pool:
            list(pool.map(lambda n: train(n, until), names))
        (a.out / 'search.json').write_text(json.dumps(table, indent=1))
        last = until
    done = {n: r[last] for n, r in table.items() if last in r}
    if 'control' not in done:
        return print('NO DECISION: the control did not finish the last round', table)
    best = max(done, key=done.get)
    best = best if done[best] >= done['control'] + .1 else 'control'
    print(json.dumps(table, indent=1), f'\nBEST DESIGN: {best}', json.dumps({**BASE, **DESIGNS[best]}), flush=True)
    return best


if __name__ == '__main__':
    main()
