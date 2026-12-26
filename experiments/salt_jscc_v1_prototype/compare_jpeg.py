"""JPEG at the same number of symbols, for comparison only. JPEG is never part of the design.

JPEG makes bits, and bits must be sent. Two exchange rates at 10 dB:
  best case  3.46 bits per symbol, the theoretical limit log2(1 + 10); no real link reaches it
  practical  2.4 bits per symbol, about 16QAM with a rate 0.6 code (our estimate)
Each picture uses the best JPEG quality that fits. If even the lowest quality does not fit, it is reported.
"""
import io, json
from pathlib import Path
import numpy as np, torch
from PIL import Image
from score import score
from swin_base import ROOT

if __name__ == "__main__":
    torch.set_num_threads(2); rows = []
    for f in sorted((ROOT / "Datasets/KODAK").glob("kodim*.png")):
        img = Image.open(f).convert("RGB"); x = np.asarray(img, float); files = []
        for q in range(1, 96):
            b = io.BytesIO(); img.save(b, "JPEG", quality=q, optimize=True, progressive=True); files.append(b)
        for symbols in (27648, 52224, 76800):
            for rate, bits in (("best case", np.log2(11)), ("practical", 2.4)):
                fit = [b for b in files if 8 * len(b.getvalue()) <= symbols * bits]
                psnr, lpips = score(np.asarray(Image.open(fit[-1]).convert("RGB"), float), x) if fit else (None, None)
                rows.append(dict(picture=f.stem, symbols=symbols, link=rate, psnr=psnr, lpips=lpips))
    out = Path(__file__).parent / "outputs"; out.mkdir(exist_ok=True); (out / "jpeg.json").write_text(json.dumps(rows, indent=1))
