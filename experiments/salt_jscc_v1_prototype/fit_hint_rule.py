"""Sets the simple hint rule from the Kodak pictures. This is a small least-squares fit, not network training.
Sums are stored per picture, so run.py can leave a test picture out of its own rule.

    python fit_hint_rule.py 64
"""
import sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from hint import features, strength, to_freq
from link import awgn, receive, send
from swin_base import ROOT, SwinBase

if __name__ == "__main__":
    C = int(sys.argv[1]); torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    base = SwinBase(C); out = {k: [] for k in ("name", "n", "sum", "sq", "shape", "device_AA", "device_AB", "receiver_AA", "receiver_AB")}
    for f in sorted((ROOT / "Datasets/KODAK").glob("kodim*.png")):
        x = np.asarray(Image.open(f).convert("RGB"), float); H, W = x.shape[:2]
        v = base.encode(x); rms = np.sqrt((v ** 2).mean())
        missing = to_freq(x - base.decode(v, H, W)); target = strength(missing)                      # what the base loses, no noise
        noisy = receive(awgn(send(v, None), 10, np.random.default_rng(1)), len(v), C, 0, rms)[0]
        out["name"].append(f.stem); out["n"].append(len(target)); out["sum"].append(target.sum(0)); out["sq"].append((target ** 2).sum(0)); out["shape"].append((missing ** 2).mean((0, 1)))
        for who, img in (("device", x), ("receiver", base.decode(noisy, H, W))):
            A = features(img); out[who + "_AA"].append(A.T @ A); out[who + "_AB"].append(A.T @ target)
        print(C, f.stem, flush=True)
    np.savez(Path(__file__).parent / f"hint_rule_C{C}.npz", **{k: np.array(v) for k, v in out.items()})
