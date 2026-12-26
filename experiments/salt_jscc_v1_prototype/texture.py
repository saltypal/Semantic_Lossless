"""TEXTURE: draws the missing detail with the strength that the hint asks for.

grain  random detail of the right strength (needs no training)
gan    Real-ESRGAN (arXiv 2107.10833, authors' small general model), topped up with grain to the hinted strength
The real SALT-JSCC trains its own GAN for this job. These two only stand in for it.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from hint import BAND, to_freq, to_image
from swin_base import ROOT


def grain(energy, rule, rng):
    """energy: (patches, 4) linear energy per band -> frequency values."""
    return rng.normal(size=(len(energy), 4, 192)) * np.sqrt(energy[:, None, BAND] * rule.shape)


class SmallGAN(nn.Module):
    def __init__(self):
        super().__init__()
        body = [nn.Conv2d(3, 64, 3, 1, 1), nn.PReLU(64)]
        for _ in range(32): body += [nn.Conv2d(64, 64, 3, 1, 1), nn.PReLU(64)]
        self.body = nn.ModuleList(body + [nn.Conv2d(64, 48, 3, 1, 1)])
        self.load_state_dict(torch.load(ROOT / "Models/pretrained_downloads/RealESRGAN/realesr-general-x4v3.pth", map_location="cpu", weights_only=True)["params"])
        self.eval()

    @torch.inference_mode()
    def forward(self, img):
        H, W = img.shape[:2]; x = torch.from_numpy(img / 255).float().permute(2, 0, 1)[None].clamp(0, 1); y = x
        for layer in self.body: y = layer(y)
        y = F.pixel_shuffle(y, 4) + F.interpolate(x, scale_factor=4)                      # the model enlarges 4 times ...
        y = F.interpolate(y, size=(H, W), mode="bicubic", antialias=True, align_corners=False)   # ... so we shrink it back
        return y[0].permute(1, 2, 0).numpy().astype(float) * 255


def add_texture(rough, hint, rule, a, rng, gan=None):
    """a is the strength knob: 0 gives the faithful rough picture, 1 gives the full hinted strength."""
    if a == 0: return rough
    H, W = rough.shape[:2]; want = a ** 2 * np.exp(hint); detail = 0
    if gan is not None:
        detail = 0.5 * to_freq(gan(rough) - rough)
        want = np.maximum(want - np.stack([(detail[..., BAND == b] ** 2).mean((1, 2)) for b in range(4)], 1), 0)
    return rough + to_image(detail + grain(want, rule, rng), H, W)
