"""The radio link: analog symbols, sent once. Two real values make one complex symbol of average power 1.

SNR is average symbol power over noise power, per complex symbol, as in SwinJSCC.
"""
from __future__ import annotations

import torch

from .model import LENGTHS, MOST


def keep(length, like):
    """1 for the values that are sent, 0 for the rest. length: one number per picture, or one per patch (B x 1 x h x w)."""
    if length.dim() == 4:
        return (torch.arange(like.shape[1], device=like.device).view(1, -1, 1, 1) < length).float()
    return (torch.arange(like.shape[1], device=like.device)[None] < length.view(-1, 1)).float()[:, :, None, None]


def scale(values, mask):
    """Average power 1 per picture, over the values that are really sent. The receiver is not told the factor."""
    values = values.float() * mask
    power = values.square().sum((1, 2, 3)) / mask.expand_as(values).sum((1, 2, 3))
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
    """Complex symbols for one picture."""
    return height * width // 256 * LENGTHS[ratio] // 2


def pack(values, length):
    """What really goes on the air for one picture: a vector of complex symbols. length: a number, or a map per patch."""
    v = values[0, :length].reshape(-1, 2) if isinstance(length, int) else \
        values[0].permute(1, 2, 0)[keep(length, values)[0].permute(1, 2, 0) > 0].view(-1, 2)
    return torch.complex(v[:, 0], v[:, 1]) / 2 ** .5


def unpack(received, height, width, length, most=MOST):
    v, h, w = torch.view_as_real(received).flatten() * 2 ** .5, height // 16, width // 16
    values = v.new_zeros(1, most, h, w)
    if not isinstance(length, int):                 # the map tells the receiver which patch every value belongs to
        by_patch = values[0].permute(1, 2, 0).contiguous()
        by_patch[keep(length, values)[0].permute(1, 2, 0) > 0] = v
        return by_patch.permute(2, 0, 1)[None]
    values[0, :length] = v.view(length, h, w)
    return values
