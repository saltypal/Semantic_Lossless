"""Final test on whole pictures. Use Kodak only once a run is finished; choose models on the validation set.

    python -m salt_jscc.evaluate --model RUN/model.pt --data DATA --set kodak --out RUN/test_kodak

Every ratio counts all symbols, the map included. PSNR after rounding to 8 bits; pictures cut to a multiple of 128.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .data import Pictures, to_float, whole
from .model import LENGTHS
from .system import load
from .train import psnr

# SwinJSCC, the authors' weights, one model per ratio, Kodak, 10 dB, measured by us on 2026-12-26
SWINJSCC = {48: 29.37, 24: 31.86, 16: 33.68, 12: 34.98}
GOAL = {48: 27.9, 24: 30.6, 16: 32.5, 12: 33.8}         # gate 1 in Docs/Learning/SALT_JSCC_V1.md


@torch.inference_mode()
def test(model, pictures, device, snrs, seeds, distance=None, fading=False, keep=None):
    rows = []
    for i, (name, x) in enumerate(whole(pictures)):
        x = to_float(x, device)
        for ratio in LENGTHS:
            for snr in snrs:
                for seed in range(seeds):
                    n = torch.tensor([LENGTHS[ratio]], device=device)
                    with torch.autocast(device.type, torch.float16, enabled=device.type == 'cuda'):
                        out = model(x, n, torch.tensor([float(snr)], device=device), fading=fading,
                                    generator=torch.Generator(device).manual_seed(1000 * seed + i))
                    row = {'picture': name, 'ratio': f'1/{ratio}', 'snr': snr, 'seed': seed, 'symbols': round(float(model.base.used[0]), 1)}
                    if row['symbols'] > x.shape[-2] * x.shape[-1] * 3 / ratio + 1:
                        raise SystemExit(f'{name}: {row["symbols"]} symbols are more than 1/{ratio} allows')
                    for k in ('faithful', 'final'):
                        if k in out:
                            y = (out[k].clamp(0, 1) * 255).round() / 255
                            row[f'{k}_psnr'] = float(psnr(y, x))
                            if distance is not None:
                                row[f'{k}_lpips'] = float(distance(y * 2 - 1, x * 2 - 1))
                    rows.append(row)
                    if keep is not None and snr == 10 and seed == 0 and i in keep['pictures']:
                        strip = torch.cat([out['faithful']] + ([out['final']] if 'final' in out else []) + [x], 3)
                        Image.fromarray((strip[0].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()).save(
                            keep['folder'] / f'{Path(name).stem}_1-{ratio}.png')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True), p.add_argument('--data', required=True), p.add_argument('--out', type=Path, required=True)
    p.add_argument('--set', default='kodak', choices=('kodak', 'clic2021', 'validation'))
    p.add_argument('--snrs', type=float, nargs='+', default=[1, 4, 7, 10, 13]), p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--no-lpips', action='store_true'), p.add_argument('--fading', action='store_true')
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    distance = None
    if not a.no_lpips:
        from .train import looks_distance
        distance = looks_distance('alex', device)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = test(load(a.model, device), Pictures(Path(a.data) / a.set), device, a.snrs, a.seeds, distance, a.fading,
                {'pictures': (0, 7, 12), 'folder': a.out})
    (a.out / 'rows.json').write_text(json.dumps(rows, indent=0))
    names, table = [k for k in rows[0] if k.endswith(('_psnr', '_lpips'))], []
    for ratio in LENGTHS:
        for snr in a.snrs:
            some = [r for r in rows if r['ratio'] == f'1/{ratio}' and r['snr'] == snr]
            line = {'ratio': f'1/{ratio}', 'snr': snr, **{k: round(float(np.mean([r[k] for r in some])), 4) for k in names}}
            if a.set == 'kodak' and snr == 10 and not a.fading:
                line.update(swinjscc=SWINJSCC[ratio], goal=GOAL[ratio], gate_1='PASS' if line['faithful_psnr'] >= GOAL[ratio] else 'FAIL')
            table.append(line)
            print(line, flush=True)
    (a.out / 'table.json').write_text(json.dumps(table, indent=1))


if __name__ == '__main__':
    main()
