"""HINT: four numbers per 16x16 patch that say how strong the missing detail is.

The four numbers: brightness detail that is coarse, medium or fine, and colour detail.
Here a simple rule guesses them from the picture alone. In the real SALT-JSCC the hyperprior does this job.
The device never decodes a picture.
"""
import numpy as np

_k, _x = np.arange(8)[:, None], np.arange(8)[None]
T = np.sqrt(2 / 8) * np.cos(np.pi * (2 * _x + 1) * _k / 16); T[0] /= np.sqrt(2)            # 8x8 frequency transform
C = np.array([[1, 1, 1], [1, 0, -1], [1, -2, 1]], float); C /= np.linalg.norm(C, axis=1, keepdims=True)   # brightness + two colours
_f = np.add.outer(np.arange(8), np.arange(8))
BAND = np.concatenate([np.where(_f < 3, 0, np.where(_f < 7, 1, 2)).ravel(), np.full(128, 3)])   # coarse, medium, fine, colour
N_HINT = 4


def to_freq(img):
    """H x W x 3 -> (patches, 4 sub-blocks, 192 values)."""
    H, W = img.shape[:2]
    p = img.reshape(H // 16, 16, W // 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 16, 3) @ C.T
    return (T @ p.reshape(-1, 2, 8, 2, 8, 3).transpose(0, 1, 3, 5, 2, 4) @ T.T).reshape(len(p), 4, 192)


def to_image(c, H, W):
    p = (T.T @ c.reshape(-1, 2, 2, 3, 8, 8) @ T).transpose(0, 1, 4, 2, 5, 3).reshape(-1, 16, 16, 3) @ C
    return p.reshape(H // 16, W // 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(H, W, 3)


def strength(c):
    """Log energy in the four bands, one row per patch."""
    return np.log(np.stack([(c[..., BAND == b] ** 2).mean((1, 2)) for b in range(N_HINT)], 1) + 0.05)


def features(img):
    """What the rule looks at: each patch's own four strengths, and those of its 32x32 block."""
    H, W = img.shape[:2]
    s = strength(to_freq(img))
    b = s.reshape(H // 32, 2, W // 32, 2, N_HINT).mean((1, 3), keepdims=True)
    b = np.broadcast_to(b, (H // 32, 2, W // 32, 2, N_HINT)).reshape(-1, N_HINT)
    return np.c_[s, b, np.ones(len(s))]


class Rule:
    """Least-squares rule. 'who' is device (sees the original) or receiver (sees only the rough picture).
    Pictures named in 'exclude' are left out, so a test picture never helps to set its own rule."""

    def __init__(self, file, who, exclude=()):
        d = np.load(file); keep = ~np.isin(d["name"], list(exclude)); n = d["n"][keep].sum()
        self.w = np.linalg.solve(d[who + "_AA"][keep].sum(0) + 1e-6 * np.eye(9), d[who + "_AB"][keep].sum(0))
        self.mean = d["sum"][keep].sum(0) / n
        self.std = np.sqrt(d["sq"][keep].sum(0) / n - self.mean ** 2)
        s = d["shape"][keep].mean(0)
        self.shape = s / np.array([s[BAND == b].mean() for b in range(N_HINT)])[BAND]

    def predict(self, img):
        return features(img) @ self.w

    def to_channel(self, h):
        """Fixed scaling known to both sides, so nothing extra has to be sent."""
        return np.clip((h - self.mean) / self.std, -3, 3)

    def from_channel(self, v, snr_db):
        s = 10 ** (snr_db / 10)
        return v * s / (1 + s) * self.std + self.mean
