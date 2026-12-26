"""SALT-JSCC V1 prototype: base + hint -> noisy channel -> rough picture + drawn texture.

    python run.py --image photo.png              one picture, saves a side-by-side
    python run.py --kodak --base 64              24 test pictures, saves a table
"""
import argparse, json
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from hint import N_HINT, Rule, strength, to_freq
from link import awgn, receive, send
from score import score
from swin_base import ROOT, SwinBase
from texture import SmallGAN, add_texture

HERE = Path(__file__).resolve().parent


def load(path):
    """Crop to a multiple of 128, which SwinJSCC needs."""
    x = np.asarray(Image.open(path).convert("RGB"), float); H, W = (n // 128 * 128 for n in x.shape[:2])
    assert H and W, "the picture must be at least 128 x 128"
    return x[:H, :W]


def transmit(x, base, rule, snr, seed):
    """Everything between the camera and the receiver. Returns rough picture, received hint, symbols used."""
    H, W = x.shape[:2]; v = base.encode(x)
    s = send(v, rule.to_channel(rule.predict(x)))                                   # DEVICE: base + hint, no decoding here
    y = awgn(s, snr, np.random.default_rng(seed))                                   # CHANNEL: once, no repeats
    b, h = receive(y, len(v), base.C, N_HINT, np.sqrt((v ** 2).mean()))             # RECEIVER
    return base.decode(b, H, W), rule.from_channel(h, snr), v, len(s)


def compare(x, name, base, gan, snr, a, seed, checks=False):
    H, W = x.shape[:2]; file = HERE / f"hint_rule_C{base.C}.npz"; rule = Rule(file, "device", [name])
    rough, hint, v, symbols = transmit(x, base, rule, snr, seed); tex = lambda h, g=None: add_texture(rough, h, rule, a, np.random.default_rng(seed + 1), g)
    out = {"base only": (rough, len(v) * base.C // 2), "base + hint, grain": (tex(hint), symbols), "base + hint, GAN + grain": (tex(hint, gan), symbols)}
    if checks:
        guess = Rule(file, "receiver", [name]).predict(rough); ideal = strength(to_freq(x - base.decode(v, H, W)))
        out["check: no hint, receiver guesses"] = (tex(guess), len(v) * base.C // 2)
        out["check: perfect hint"] = (tex(rule.from_channel(rule.to_channel(ideal) , 99)), symbols)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--image"); p.add_argument("--kodak", action="store_true"); p.add_argument("--base", type=int, default=64, choices=(32, 64, 96))
    p.add_argument("--snr", type=float, default=10); p.add_argument("--strength", type=float, default=0.7); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--first", type=int, default=1); p.add_argument("--last", type=int, default=24); p.add_argument("--threads", type=int, default=4); p.add_argument("--out", default=str(HERE / "outputs"))
    o = p.parse_args(); torch.set_num_threads(o.threads); out = Path(o.out); out.mkdir(parents=True, exist_ok=True); base, gan = SwinBase(o.base), SmallGAN()
    if o.kodak:
        rows = []
        for i in range(o.first, o.last + 1):
            x = load(ROOT / f"Datasets/KODAK/kodim{i:02d}.png")
            for k, (img, n) in compare(x, f"kodim{i:02d}", base, gan, o.snr, o.strength, o.seed + i, True).items():
                psnr, lpips = score(img, x); rows.append(dict(picture=i, base=o.base, snr=o.snr, version=k, symbols=n, psnr=psnr, lpips=lpips))
            (out / f"kodak_C{o.base}_{o.snr:g}dB_{o.first:02d}-{o.last:02d}.json").write_text(json.dumps(rows, indent=1)); print(f"base {o.base}: picture {i} done", flush=True)
        return
    assert o.image, "give --image or --kodak"
    x = load(o.image); res = compare(x, Path(o.image).stem, base, gan, o.snr, o.strength, o.seed); res["original"] = (x, None); H, W = x.shape[:2]
    sheet = Image.new("RGB", (len(res) * (W + 10) + 10, H + 50), "white"); d = ImageDraw.Draw(sheet)
    for j, (k, (img, n)) in enumerate(res.items()):
        t = k if n is None else "%s | %d symbols | %.2f dB | LPIPS %.3f" % (k, n, *score(img, x)); print(t)
        d.text((14 + j * (W + 10), 16), t, fill="black", font_size=16); sheet.paste(Image.fromarray(np.clip(img, 0, 255).round().astype(np.uint8)), (10 + j * (W + 10), 40))
    f = out / f"{Path(o.image).stem}_C{o.base}_{o.snr:g}dB.png"; sheet.save(f); print("saved", f)


if __name__ == "__main__":
    main()
