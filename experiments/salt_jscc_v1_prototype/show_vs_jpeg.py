"""Close-ups at the same number of symbols: JPEG, faithful picture, final picture, original."""
import io
import numpy as np, torch
from PIL import Image, ImageDraw
from hint import Rule
from run import HERE, load, transmit
from swin_base import ROOT, SwinBase
from texture import add_texture

if __name__ == "__main__":
    torch.set_num_threads(2); base = SwinBase(64); w, h = 340, 240; rows = []
    for name, (a, b) in (("kodim13", (60, 230)), ("kodim08", (420, 200)), ("kodim24", (330, 60))):
        f = ROOT / f"Datasets/KODAK/{name}.png"; x = load(f); rule = Rule(HERE / "hint_rule_C64.npz", "device", [name])
        rough, hint, _, n = transmit(x, base, rule, 10, int(name[-2:])); final = add_texture(rough, hint, rule, 0.7, np.random.default_rng(1)); jpg = None
        for q in range(1, 96):
            buf = io.BytesIO(); Image.fromarray(x.astype(np.uint8)).save(buf, "JPEG", quality=q, optimize=True, progressive=True)
            if 8 * len(buf.getvalue()) > n * 2.4: break
            jpg = np.asarray(Image.open(buf), float)
        rows.append([np.clip(i, 0, 255).round().astype(np.uint8)[b:b + h, a:a + w] for i in (jpg, rough, final, x)])
    sheet = Image.new("RGB", (4 * (w + 10) + 10, 3 * (h + 10) + 40), "white"); d = ImageDraw.Draw(sheet)
    for j, t in enumerate((f"JPEG, {n:,} symbols", "Prototype, faithful (base only)", f"Prototype, final, {n:,} symbols", "Original")): d.text((12 + j * (w + 10), 12), t, fill="black", font_size=16)
    for i, r in enumerate(rows):
        for j, c in enumerate(r): sheet.paste(Image.fromarray(c), (10 + j * (w + 10), 40 + i * (h + 10)))
    sheet.save(HERE / "outputs/close_up_vs_jpeg.png")
