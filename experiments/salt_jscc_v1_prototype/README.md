# SALT-JSCC V1 prototype (2026-12-26)

Main designer: the project owner. This prototype shows the **whole chain** with models that already exist. Nothing here was trained by us, and it is not SALT-JSCC itself.

```
picture ─► SwinJSCC encoder ─► BASE ─┐                      ┌─► SwinJSCC decoder ─► rough picture ─┐
   └─────► hint rule ────────► HINT ─┴─► noisy channel ─────┴─► hint ────────────► texture ────────┴─► final picture
```

| Part | In this prototype | In the real SALT-JSCC V1 |
|---|---|---|
| Base | SwinJSCC, authors' weights ([2308.09361](https://arxiv.org/abs/2308.09361)) | Our own light Swin encoder and Swin decoder |
| Hint | A simple rule on the picture's own detail (least squares, set on Kodak, test picture left out) | The hyperprior |
| Texture | Random grain, or Real-ESRGAN ([2107.10833](https://arxiv.org/abs/2107.10833)) topped up with grain | Our own trained GAN |

## Run it
```
python test_prototype.py                       # quick checks
python run.py --image photo.png --base 64      # one picture, saves a side-by-side in outputs/
python run.py --kodak --base 64                # 24 test pictures
```
- `--base` 32, 64 or 96 values per patch. `--strength` 0 (faithful) to 1 (full texture). `--snr` works best at 10 dB, because the weights were trained there.
- Any Python with torch, numpy and Pillow. CPU only.
- Files: `swin_base.py` (base), `hint.py` (hint), `link.py` (channel), `texture.py` (texture), `score.py` (scores), `fit_hint_rule.py` (sets the rule).

## Pass marks, fixed before the test
Kodak, 24 pictures, 10 dB, strength 0.7 everywhere, not tuned.

| | Pass |
|---|---|
| P1. The base is right | PSNR within 0.1 dB of our earlier 29.37, 31.86 and 33.68 dB |
| P2. The device can make the hint alone | Its hint keeps at least 70% of the LPIPS gain of a perfect hint, measured from "receiver guesses, no hint" |
| P3. Better than JPEG | Higher PSNR **and** lower LPIPS than JPEG at the same number of symbols |

## Results (2026-12-26, one noise trial)
| Base | Base only | Base + hint, grain | Base + hint, GAN + grain | No hint, receiver guesses | Perfect hint |
|---|---|---|---|---|---|
| 32 (27,648 symbols with hint) | 29.38 dB, 0.219 | **28.06 dB, 0.125** | 28.01 dB, 0.129 | 28.19 dB, 0.151 | 27.93 dB, 0.107 |
| 64 (52,224) | 31.87 dB, 0.121 | **30.64 dB, 0.069** | 30.38 dB, 0.081 | 30.74 dB, 0.081 | 30.52 dB, 0.061 |
| 96 (76,800) | 33.69 dB, 0.071 | **32.57 dB, 0.045** | 32.12 dB, 0.062 | 32.63 dB, 0.050 | 32.46 dB, 0.043 |

Second number: LPIPS-Alex, lower looks better.

- **P1 passes.**
- **P2 fails for bases 32 and 64:** the device's hint keeps 61%, 61% and 72% of the gain of a perfect one.
- **P3 passes**, also against a link at the theoretical limit. JPEG numbers: `python table.py`. Close-ups: `outputs/close_up_vs_jpeg.png`.
- Most of the gain comes from drawing texture at all. At equal symbols the hint adds 6 to 8%.
- The ready-made GAN is worse than plain grain here. A GAN must be trained for this job.

Other scripts: `compare_jpeg.py`, `show_vs_jpeg.py`, `table.py`.

## What is not realistic
- SwinJSCC's encoder is about 40 times heavier than the one planned.
- SwinJSCC's decoder is given the picture's average power for free (one number, not counted), as in the authors' code.
- The hint rule was set on Kodak itself, with the test picture left out. A real one needs other pictures.
- LPIPS can be flattered by grain. Always look at the pictures too.
