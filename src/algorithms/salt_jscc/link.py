"""The radio link: analog symbols, sent once. Two real values make one complex symbol of average power 1.

SNR is average symbol power over noise power, per complex symbol, as in SwinJSCC.
"""
from __future__ import annotations

import torch

from .model import HINT, LENGTHS, MOST


def keep(length, like):
    """1 for the base values that are sent, 0 for the rest. length: one number per picture."""
    return (torch.arange(like.shape[1], device=like.device)[None] < length.view(-1, 1)).to(like.dtype)[:, :, None, None]


def scale(values, mask):
    """Average power 1 per picture, over the values that are really sent. The receiver is not told the factor."""
    values = values.float() * mask
    power = values.square().sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * values.shape[-1] * values.shape[-2])
    return values / power.clamp_min(1e-12).sqrt().view(-1, 1, 1, 1)


def channel(values, snr_db, mask=1., fading=False, generator=None):
    """Adds noise. With fading, both values of a symbol share one random gain, which the receiver knows and undoes."""
    draw = lambda *shape: torch.randn(*shape, device=values.device, generator=generator)
    noise, spread = draw(*values.shape), 10 ** (-snr_db.float().view(-1, 1, 1, 1) / 20)
    if not fading:
        return (values + spread * noise) * mask
    b, c, h, w = values.shape
    gain = draw(b, c // 2, h, w, 2).square().mean(-1).repeat_interleave(2, 1)
    return (gain * values + gain.sqrt() * spread * noise) / (gain + spread.square()) * mask


def symbols(height, width, ratio):
    """Complex symbols for one picture, hint included."""
    return height * width // 256 * (LENGTHS[ratio] + HINT) // 2


def pack(base, hint, length):
    """What really goes on the air for one picture: a vector of complex symbols."""
    v = torch.cat([base[0, :length].flatten(), hint[0].flatten()]).view(-1, 2)
    return torch.complex(v[:, 0], v[:, 1]) / 2 ** .5


def unpack(received, height, width, length):
    v, h, w = torch.view_as_real(received).flatten() * 2 ** .5, height // 16, width // 16
    base = v.new_zeros(1, MOST, h, w)
    base[0, :length] = v[:length * h * w].view(length, h, w)
    return base, v[length * h * w:].view(1, HINT, h, w)
