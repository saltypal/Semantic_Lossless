"""Neural architecture search with one shared network, after Single Path One-Shot (1904.00420).

1. SUPERNET. One big encoder holds every design inside it: a small design uses only the first features of each layer.
   Every training step picks one design at random, so all designs learn while only one network is trained.
       python -m salt_jscc.train base --data DATA --out NAS --set 'encoder={"super": true}'
2. EVOLUTION. Score 40 random designs with the shared weights. Keep the best 10, mix and change them, score the
   children, repeat. No training is needed for this, so hundreds of designs can be tried.
       python -m salt_jscc.nas --model NAS/model.pt --data DATA --out NAS/result.json
3. The winner must then be trained alone. Shared weights only rank designs, they do not show final quality.

VALUE is the rule of search.py: SCORE - 0.005 dB for every millisecond on one processor core.
"""
import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

WIDTHS, KINDS, GROWS, PLACES = (96, 128, 160, 192, 256), ('swin', 'conv', 'none'), (1, 2), 6
MOST_WIDTH, PRICE = max(WIDTHS), .005


def random_design(r):
    return {'width': r.choice(WIDTHS), 'blocks': [(r.choice(KINDS), r.choice(GROWS)) for _ in range(PLACES)]}


def child(r, a, b, change=.15):
    """Takes every choice from one of two parents, and sometimes changes it."""
    new, other = random_design(r), lambda x, y, z: z if r.random() < change else r.choice((x, y))
    return {'width': other(a['width'], b['width'], new['width']), 'blocks': [other(*t) for t in zip(a['blocks'], b['blocks'], new['blocks'])]}


def key(d):
    """'none' places do nothing, wherever they are: two designs that differ only there are the same."""
    return d['width'], tuple(tuple(b) for b in d['blocks'] if b[0] != 'none')


def alone(d):
    """The settings that build this design as a normal encoder, to train it alone."""
    return {'wavelet': True, 'robust': True, 'widths': [d['width']],
            'blocks': [[kind, grow, 0 if i % 2 == 0 or kind == 'conv' else 4] for i, (kind, grow) in enumerate(d['blocks']) if kind != 'none']}


def count():
    """How many truly different designs there are."""
    kinds = (len(KINDS) - 1) * len(GROWS)
    return len(WIDTHS) * sum(kinds ** n for n in range(PLACES + 1))


def lin(layer, x, o, i):
    """The first i inputs and o outputs of a bigger linear layer."""
    return F.linear(x, layer.weight[:o, :i], layer.bias[:o])


def norm(layer, x):
    c = x.shape[-1]
    return F.layer_norm(x, (c,), layer.weight[:c], layer.bias[:c])


class Place(nn.Module):
    """One place in the encoder. It holds a Swin block and a light conv block of full width; a design uses one or none."""

    def __init__(self, shift):
        super().__init__()
        from .model import WINDOW, LightConv, SwinBlock
        c, self.window = MOST_WIDTH, WINDOW
        self.swin, self.conv = SwinBlock(c, c // 32, shift, max(GROWS)), LightConv(c, max(GROWS))
        self.q, self.k, self.v = nn.Linear(c, c), nn.Linear(c, c), nn.Linear(c, c)
        del self.swin.qkv

    def forward(self, x, kind, grow):
        c = x.shape[1]
        if kind == 'conv':
            m = self.conv
            y = F.conv2d(x, m.spread.weight[:c], m.spread.bias[:c], padding=3, groups=c).permute(0, 2, 3, 1)
            y = F.gelu(F.linear(norm(m.norm, y), m.up.weight[:grow * c, :c, 0, 0], m.up.bias[:grow * c]))
            return x + F.linear(y, m.down.weight[:c, :grow * c, 0, 0], m.down.bias[:c]).permute(0, 3, 1, 2)
        m, heads, n = self.swin, c // 32, self.window ** 2
        x = x.permute(0, 2, 3, 1)
        b, h, w, _ = x.shape
        y, bias = norm(m.norm1, x), m.place[:, :heads][m.apart].permute(2, 0, 1)[None]
        if m.shift:
            y, bias = torch.roll(y, (-m.shift, -m.shift), (1, 2)), (bias + m._wall(h, w, x.device)).repeat(b, 1, 1, 1)
        y = m._split(y)
        q, k, v = (lin(f, y, c, c).view(len(y), n, heads, 32).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)).transpose(1, 2).reshape(-1, n, c)
        y = m._join(lin(m.out, y, c, c), h, w)
        x = x + (torch.roll(y, (m.shift, m.shift), (1, 2)) if m.shift else y)
        return (x + lin(m.mlp[2], F.gelu(lin(m.mlp[0], norm(m.norm2, x), grow * c, c)), c, grow * c)).permute(0, 3, 1, 2)


class SuperEncoder(nn.Module):
    """The patch encoder of model.py with every design inside. `design` chooses one; in training every step draws its own."""

    def __init__(self):
        super().__init__()
        from .model import MOST, ChannelNorm, RobustMod, Wavelet
        c = MOST_WIDTH
        self.waves, self.start = nn.Sequential(Wavelet(), nn.PixelUnshuffle(4)), nn.Conv2d(768, c, 1)
        self.places = nn.ModuleList(Place(0 if i % 2 == 0 else 4) for i in range(PLACES))
        self.robust, self.last, self.head = RobustMod(c), ChannelNorm(c), nn.Conv2d(c, MOST, 1)
        self.register_buffer('steps', torch.zeros(()))
        self.design = {'width': 160, 'blocks': [('swin', 2)] * 2 + [('none', 2)] * (PLACES - 2)}      # today's patch encoder

    def forward(self, x, length, snr_db):
        d = self.design
        if self.training:                           # the same draw on both GPUs: it depends only on the step
            self.steps += 1
            d = random_design(random.Random(f'design:{int(self.steps)}'))
        c, most = d['width'], self.head.out_channels
        x = F.conv2d(self.waves(x - .5), self.start.weight[:c], self.start.bias[:c])
        for place, (kind, grow) in zip(self.places, d['blocks']):
            x = x if kind == 'none' else place(x, kind, grow)
        m = self.robust
        grow, move = (t[:, :c, None, None] for t in m.told(torch.stack([length.float() / most, snr_db.float() / 10], 1)).chunk(2, 1))
        y = F.conv2d(norm(m.norm, x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), m.read.weight[:c, :c], m.read.bias[:c])
        x = x * (1 + F.conv2d(F.gelu(y * (1 + grow) + move), m.scale.weight[:c, :c], m.scale.bias[:c]))
        return F.conv2d(norm(self.last, x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), self.head.weight[:, :c], self.head.bias)


@torch.inference_mode()
def times(encoder, rounds=5):
    """Milliseconds on one core for every width and block, measured once. A design's time is the sum of its parts."""
    threads, table = torch.get_num_threads(), {}
    torch.set_num_threads(1)
    at = torch.tensor([64]), torch.tensor([10.])

    def clock(d):
        encoder.design, all_ = d, []
        for _ in range(rounds + 1):
            start = time.perf_counter()
            encoder(torch.zeros(1, 3, 512, 768), *at)
            all_.append(1000 * (time.perf_counter() - start))
        return sorted(all_[1:])[rounds // 2]
    for w in WIDTHS:
        table[w] = clock({'width': w, 'blocks': []})
        for b in [(k, g) for k in KINDS if k != 'none' for g in GROWS]:
            table[w, b] = max(0., (clock({'width': w, 'blocks': [b] * 2}) - table[w]) / 2)
    torch.set_num_threads(threads)
    return table


def evolve(judge, generations=12, size=40, parents=10, seed=0):
    """judge(design) -> dict with 'value'. Returns every design tried, best first."""
    r, tried = random.Random(seed), {}

    def add(d):
        if key(d) not in tried:
            tried[key(d)] = {'design': d, **judge(d)}
    while len(tried) < size:
        add(random_design(r))
    for g in range(generations):
        best = sorted(tried.values(), key=lambda t: -t['value'])[:parents]
        print(f'generation {g}: {len(tried)} designs tried, best VALUE {best[0]["value"]:.3f}', best[0], flush=True)
        for _ in range(size):
            a, b = r.sample(best, 2)
            add(child(r, a['design'], b['design']))
    return sorted(tried.values(), key=lambda t: -t['value'])


def main(argv=None):
    from .data import Pictures, to_float, whole
    from .model import LENGTHS
    from .system import load
    from .train import psnr
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True), p.add_argument('--data', required=True), p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pictures', type=int, default=20), p.add_argument('--generations', type=int, default=12), p.add_argument('--size', type=int, default=40)
    a = p.parse_args(argv)
    base = load(a.model).base
    clock = times(base.encoder)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base.to(device)
    xs = [to_float(x, device) for _, x in whole(Pictures(Path(a.data) / 'validation'), a.pictures)]

    @torch.inference_mode()
    def judge(d):
        base.encoder.design, scores = d, []
        for i, x in enumerate(xs):
            for n in LENGTHS.values():
                with torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
                    x0 = base(x, torch.tensor([n], device=device), torch.tensor([10.], device=device), generator=torch.Generator(device).manual_seed(i))[0]
                scores.append(float(psnr(x0, x)))
        score, ms = sum(scores) / len(scores), clock[d['width']] + sum(clock[d['width'], tuple(b)] for b in d['blocks'] if b[0] != 'none')
        return {'score': round(score, 3), 'ms': round(ms, 1), 'value': round(score - PRICE * ms, 4)}
    print(count(), 'different designs are possible', flush=True)
    today = judge(dict(base.encoder.design))
    tried = evolve(judge, a.generations, a.size, min(10, a.size))
    front, top = [], -1.                            # the best score for every speed
    for t in sorted(tried, key=lambda t: t['ms']):
        if t['score'] > top:
            front.append(t)
            top = t['score']
    a.out.write_text(json.dumps({'today': today, 'best': tried[0], 'front': front, 'tried': tried}, indent=1))
    print('TODAY', today, '\nNAS BEST', tried[0], '\nBEST FOR EVERY SPEED', *front, sep='\n')
    return tried


if __name__ == '__main__':
    main()
