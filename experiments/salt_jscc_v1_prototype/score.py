"""SCORES: PSNR (truth, higher is better) and LPIPS-Alex v0.1 (looks, lower is better; Zhang et al. 2018)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from swin_base import ROOT

_net = _lin = None
_shift = torch.tensor([-.030, -.088, -.188])[None, :, None, None]; _scale = torch.tensor([.458, .448, .450])[None, :, None, None]


def _load():
    global _net, _lin
    c, r = nn.Conv2d, nn.ReLU
    _net = nn.Sequential(c(3, 64, 11, 4, 2), r(), nn.MaxPool2d(3, 2), c(64, 192, 5, padding=2), r(), nn.MaxPool2d(3, 2), c(192, 384, 3, padding=1), r(), c(384, 256, 3, padding=1), r(), c(256, 256, 3, padding=1), r()).eval()
    d = ROOT / "Models/pretrained_downloads/LPIPS_Alex"
    w = torch.load(d / "alexnet-owt-7be5be79.pth", map_location="cpu", weights_only=True)
    _net.load_state_dict({k[9:]: v for k, v in w.items() if k.startswith("features.")})
    w = torch.load(d / "alex_lin_v0.1.pth", map_location="cpu", weights_only=True); _lin = [w[f"lin{i}.model.1.weight"] for i in range(5)]


def _feat(img):
    x = (torch.from_numpy(img / 127.5 - 1).float().permute(2, 0, 1)[None] - _shift) / _scale; out = []
    for i, layer in enumerate(_net):
        x = layer(x)
        if i in (1, 4, 7, 9, 11): out.append(x / (x.pow(2).sum(1, keepdim=True).sqrt() + 1e-10))
    return out


@torch.inference_mode()
def score(img, ref):
    if _net is None: _load()
    q = np.clip(img, 0, 255).round(); mse = ((q - ref) ** 2).mean()
    lpips = sum(float(F.conv2d((a - b) ** 2, w).mean()) for a, b, w in zip(_feat(q), _feat(ref), _lin))
    return (10 * np.log10(65025 / mse) if mse else np.inf), lpips
