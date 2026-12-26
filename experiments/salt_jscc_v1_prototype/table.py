"""Averages of everything in outputs/ :  python table.py"""
import json
from pathlib import Path
import numpy as np

out = Path(__file__).parent / "outputs"; g = {}
for f in sorted(out.glob("kodak_*.json")):
    for r in json.loads(f.read_text()): g.setdefault((r["symbols"] if "check" not in r["version"] else r["base"] * 768 + 1, r["snr"], r["version"], r["base"]), []).append((r["psnr"], r["lpips"]))
for (n, snr, v, c), a in sorted(g.items(), key=lambda t: (t[0][3], t[0][2])): print(f"base {c}  {snr:g} dB  {v:34s} {np.mean(a, 0)[0]:6.2f} dB  LPIPS {np.mean(a, 0)[1]:.3f}  ({len(a)} pictures)")
if (out / "jpeg.json").exists():
    g = {}
    for r in json.loads((out / "jpeg.json").read_text()): g.setdefault((r["symbols"], r["link"]), []).append((r["psnr"], r["lpips"]))
    for (n, l), a in sorted(g.items()): b = [t for t in a if t[0] is not None]; print(f"JPEG {n} symbols, {l:10s} {np.mean(b, 0)[0]:6.2f} dB  LPIPS {np.mean(b, 0)[1]:.3f}  ({len(b)} pictures, {len(a) - len(b)} did not fit)")
