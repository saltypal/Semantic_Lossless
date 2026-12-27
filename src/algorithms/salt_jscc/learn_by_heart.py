"""Gate 0: can the base learn a few pictures by heart? If not, something is broken and a long run is wasted.

    python -m salt_jscc.learn_by_heart --data DATA

Ratio 1/12 and no noise. Pass mark, fixed before the first run: 35 dB on 10 pictures.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from .data import Crops, Pictures, to_float
from .model import LENGTHS
from .system import Base
from .train import psnr, psnr_loss


def run(data, encoder=None, pictures=10, crop=256, steps=3000, goal=35., minutes=10., lr=5e-4):
    device, begun = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), time.monotonic()
    torch.manual_seed(0)
    crops = Crops(Pictures(Path(data) / 'main'), crop)
    x = to_float(torch.stack([crops[i] for i in range(pictures)]), device)
    base, n, silent = Base(encoder).to(device), torch.full((pictures,), LENGTHS[12], device=device), torch.full((pictures,), 80., device=device)
    optimizer, scaler, best = torch.optim.AdamW(base.parameters(), lr), torch.amp.GradScaler('cuda', enabled=device.type == 'cuda'), 0.
    for step in range(1, steps + 1):
        optimizer.param_groups[0]['lr'] = lr * min(1, step / 100) * (1 if step < .6 * steps else .3)
        with torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
            x0 = base(x, n, silent)[0]
            loss = psnr_loss(x0, x)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(base.parameters(), 1.)
        scaler.step(optimizer), scaler.update()
        if step % 50 == 0:
            best = max(best, float(psnr(x0.detach(), x).mean()))
            print(f'step {step}: {best:.2f} dB, {time.monotonic() - begun:.0f} s', flush=True)
            if best >= goal or time.monotonic() - begun > 60 * minutes:
                break
    print('GATE 0', 'PASS' if best >= goal else 'FAIL', f'{best:.2f} dB, needed {goal} dB', flush=True)
    return best


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True), p.add_argument('--encoder', default='{}', type=json.loads)
    a = p.parse_args()
    sys.exit(0 if run(a.data, a.encoder) >= 35 else 1)
