"""SALT-JSCC V3: a light encoder with a map on the device, and a heavy decoder at the base station.

LightEncoder  keeps every number of the picture down to 1/8 size, then mixes convolution with one window attention
Planner       the map: guesses how bad every 32x32 block will look for 4 message lengths, and spends the budget where it helps most

Blocks: ConvNeXt V2 (2301.00808), with its normalisation made local, and Swin (2103.14030).
Sending more values for harder areas: NTSCC (2112.10961) does it with an entropy model; here a small network guesses the error.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model import MOST, ChannelNorm, RobustMod, SwinBlock, Wavelet

VALUES = 256                                        # most values one patch can send: twice the longest average
LEVELS = (.5, 1., 1.5, 2.)                          # length of a block, as a multiple of the average. 4 levels = 2 bits
SIDE = 2                                            # a block of the map is 2x2 patches = 32x32 pixels


class LocalResponse(nn.Module):
    """Global Response Normalization of ConvNeXt V2, over 7x7 places instead of the whole picture.

    It lets the channels compete, so they do not all learn the same thing. Local, so that a big picture can still be
    encoded in strips and a 256-pixel training crop behaves like a full picture. Begins as "change nothing".
    """

    def __init__(self, dim):
        super().__init__()
        self.gain, self.move = nn.Parameter(torch.zeros(1, dim, 1, 1)), nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):      # squares overflow in half precision
            y = x.float()
            strength = (F.avg_pool2d(y.square(), 7, 1, 3, count_include_pad=False) + 1e-6).sqrt()
            y = y + self.gain * y * strength / strength.mean(1, keepdim=True) + self.move
        return y.to(x.dtype)


class ConvBlock(nn.Module):
    """ConvNeXt V2 block with a local response normalisation."""

    def __init__(self, dim, grow=2):
        super().__init__()
        self.spread, self.norm = nn.Conv2d(dim, dim, 7, padding=3, groups=dim), ChannelNorm(dim)
        self.up, self.respond, self.down = nn.Conv2d(dim, grow * dim, 1), LocalResponse(grow * dim), nn.Conv2d(grow * dim, dim, 1)

    def forward(self, x):
        return x + self.down(self.respond(F.gelu(self.up(self.norm(self.spread(x))))))


class LightEncoder(nn.Module):
    """Picture -> wavelet -> 192 numbers at 1/8 size -> `width` numbers at 1/16 size -> up to 256 values per patch.

    192 numbers per 8x8 pixels is exactly the whole picture: nothing can be lost before the network has looked at it.
    V2 squeezed 768 numbers into 160 in its very first layer.
    """

    def __init__(self, width=256, early=2, late=('conv', 'swin', 'conv')):
        super().__init__()
        self.start = nn.Sequential(Wavelet(), nn.PixelUnshuffle(2))
        self.fine = nn.Sequential(*(ConvBlock(192) for _ in range(early)))
        self.shrink = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(768, width, 1))
        self.coarse = nn.Sequential(*(ConvBlock(width) if kind == 'conv' else SwinBlock(width, width // 32, 0, 2) for kind in late))
        self.norm, self.robust, self.values = ChannelNorm(width), RobustMod(width), nn.Conv2d(width, VALUES, 1)

    def forward(self, x, length, snr_db):
        """Returns all values of every patch, and the features that the planner reads.
        The normalisation comes before RobustMod: after it, it would undo the strength that RobustMod gives to a patch."""
        features = self.norm(self.coarse(self.shrink(self.fine(self.start(x - .5)))))
        return self.values(self.robust(features, length, snr_db)), features


def importance(guess):
    """How much every block counts, B x 1 x h x w. 1 everywhere = all pixels count the same, which gives the best PSNR.
    guess: expected log error per level, B x 4 x h x w. The lowest level comes first."""
    # TODO(human): optional. Return more than 1 for the blocks that you want to protect more than PSNR would.
    return torch.ones_like(guess[:, :1])


def map_values(snr_db):
    """What sending the map costs, in values per patch: 2 bits per block, at half of the channel capacity."""
    symbols_per_block = 2 / (.5 * torch.log2(1 + 10 ** (snr_db.float() / 10)))
    return 2 * symbols_per_block / SIDE ** 2


class Planner(nn.Module):
    """Chooses the length of every block. The average, with the map included, never passes the budget."""

    def __init__(self, dim, hidden=64):
        super().__init__()
        self.read, self.told = nn.Conv2d(dim, hidden, 1), nn.Linear(2, hidden)
        self.look = nn.Sequential(nn.GELU(), nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.Conv2d(hidden, hidden, 1),
                                  nn.GELU(), nn.Conv2d(hidden, len(LEVELS), 1))
        with torch.no_grad():
            self.look[-1].bias.copy_(torch.tensor([-5.] + [-1.] * (len(LEVELS) - 1)))       # begins near 22 dB, better with more values

    def forward(self, features, length, snr_db):
        """Expected log error of every block at every level. More values never look worse."""
        told = self.told(torch.stack([length.float() / MOST, snr_db.float() / 10], 1))[:, :, None, None]
        with torch.autocast(features.device.type, enabled=False):       # features.detach(): guessing must not disturb the encoder
            first, less = self.look(F.avg_pool2d(self.read(features.detach().float()), SIDE) + told.float()).split([1, len(LEVELS) - 1], 1)
            return torch.cat([first, first - F.softplus(less).cumsum(1)], 1)


@torch.no_grad()
def share_out(guess, length, snr_db):
    """Spends the budget: the smallest expected error whose average length fits. Returns the level of every block, 0 to 3.

    One price per value for the whole picture: a block buys more values as long as they are worth the price. The price is
    found by halving. If the map is not expected to pay for itself, every block gets the average and no map is sent.
    """
    error = guess.float().exp() * importance(guess)
    sizes = torch.tensor(LEVELS, device=guess.device).view(1, -1, 1, 1) * length.float().view(-1, 1, 1, 1)
    budget = length.float() - map_values(snr_db)
    low, high = torch.full_like(budget, -26.), torch.full_like(budget, 4.)              # natural log of the price
    choose = lambda price: (error + price.exp().view(-1, 1, 1, 1) * sizes).argmin(1, keepdim=True)
    spent = lambda level: sizes.expand_as(error).gather(1, level).mean((1, 2, 3))
    for _ in range(26):
        middle = (low + high) / 2
        over = spent(choose(middle)) > budget
        low, high = torch.where(over, middle, low), torch.where(over, high, middle)
    level = choose(high)
    pays = error.gather(1, level).mean((1, 2, 3)) < error[:, 1].mean((1, 2))
    fits = spent(level) <= budget
    use = pays & fits
    return torch.where(use.view(-1, 1, 1, 1), level, torch.ones_like(level)), use


def lengths(level, length):
    """Level of every block -> values of every patch, B x 1 x h x w."""
    per_block = torch.tensor(LEVELS, device=level.device)[level] * length.float().view(-1, 1, 1, 1)
    return F.interpolate(per_block, scale_factor=SIDE, mode='nearest')


def block_error(x0, x):
    """The true log error of every block."""
    return (F.avg_pool2d((x0 - x).float().square().mean(1, keepdim=True), 16 * SIDE) + 1e-6).log()
