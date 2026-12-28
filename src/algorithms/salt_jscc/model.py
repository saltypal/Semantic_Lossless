"""The networks of SALT-JSCC V1.

device    Encoder     picture -> values (the first 32, 64, 96 or 128 per 16x16 patch are sent)
receiver  Decoder     received values -> faithful picture x0
          Generator   x0 + decoder features -> texture; final picture = x0 + strength * texture
training  Judge       tells real pictures from generated ones

Swin blocks: Swin Transformer (2103.14030), used for JSCC by SwinJSCC (2308.09361).
Light conv blocks: ConvNeXt style (2201.03545).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

LENGTHS = {48: 32, 24: 64, 16: 96, 12: 128}         # ratio 1/48 ... 1/12 -> values per patch
MOST = max(LENGTHS.values())
WINDOW = 8
MULTIPLE = 128                                      # picture sides must be a multiple of this


class ChannelNorm(nn.LayerNorm):
    """Layer norm over the channels of a B x C x H x W tensor."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class LightConv(nn.Module):
    def __init__(self, dim, grow):
        super().__init__()
        self.spread = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm, self.up, self.down = ChannelNorm(dim), nn.Conv2d(dim, grow * dim, 1), nn.Conv2d(grow * dim, dim, 1)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(self.norm(self.spread(x)))))


class SwinBlock(nn.Module):
    """Attention inside 8x8 windows. Every second block shifts the windows by 4 so that neighbours can talk."""

    def __init__(self, dim, heads, shift, grow):
        super().__init__()
        self.heads, self.shift = heads, shift
        self.norm1, self.qkv, self.out = nn.LayerNorm(dim), nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.norm2, self.mlp = nn.LayerNorm(dim), nn.Sequential(nn.Linear(dim, grow * dim), nn.GELU(), nn.Linear(grow * dim, dim))
        self.place = nn.Parameter(nn.init.trunc_normal_(torch.zeros((2 * WINDOW - 1) ** 2, heads), std=.02))
        at = torch.stack(torch.meshgrid(torch.arange(WINDOW), torch.arange(WINDOW), indexing='ij')).flatten(1)
        apart = at[:, :, None] - at[:, None] + WINDOW - 1
        self.register_buffer('apart', apart[0] * (2 * WINDOW - 1) + apart[1], persistent=False)
        self._walls = {}

    def _split(self, x):
        b, h, w, c = x.shape
        return x.view(b, h // WINDOW, WINDOW, w // WINDOW, WINDOW, c).transpose(2, 3).reshape(-1, WINDOW ** 2, c)

    def _join(self, x, h, w):
        c = x.shape[-1]
        return x.view(-1, h // WINDOW, w // WINDOW, WINDOW, WINDOW, c).transpose(2, 3).reshape(-1, h, w, c)

    def _wall(self, h, w, device):
        """After shifting, pixels from opposite picture edges share a window. This stops them from mixing."""
        if (h, w, device) not in self._walls:
            area, n, cuts = torch.zeros(1, h, w, 1, device=device), 0, (slice(0, -WINDOW), slice(-WINDOW, -self.shift), slice(-self.shift, None))
            for a in cuts:
                for b in cuts:
                    area[:, a, b], n = n, n + 1
            area = self._split(area)[..., 0]
            self._walls[h, w, device] = (area[:, None] != area[:, :, None]).float()[:, None] * -100.
        return self._walls[h, w, device]

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        b, h, w, c = x.shape
        y = self.norm1(x)
        bias = self.place[self.apart].permute(2, 0, 1)[None]
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (1, 2))
            bias = (bias + self._wall(h, w, x.device)).repeat(b, 1, 1, 1)
        y = self._split(y)
        q, k, v = self.qkv(y).view(len(y), WINDOW ** 2, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        y = self._join(self.out(y.transpose(1, 2).reshape(-1, WINDOW ** 2, c)), h, w)
        x = x + (torch.roll(y, (self.shift, self.shift), (1, 2)) if self.shift else y)
        return (x + self.mlp(self.norm2(x))).permute(0, 3, 1, 2)


class Wavelet(nn.Module):
    """Splits every 4x4 block into 1 rough and 15 detail values (two-level Haar, all bands), without losing anything.

    Detail values are naturally tiny beside brightness, so a network tends to overlook them. Each of the 48 values gets
    its own learned scale, which starts higher for finer detail. Wavelets inside vision transformers: Wave-ViT (2207.04978).
    """

    def __init__(self):
        super().__init__()
        h = torch.tensor([[1., 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]]) / 2       # rough to fine
        self.register_buffer('waves', torch.einsum('ai,bj->abij', h, h).reshape(16, 1, 4, 4), persistent=False)
        fine = (torch.arange(4)[:, None] + torch.arange(4)[None]).flatten()                            # 0 (rough) to 6
        self.scale = nn.Parameter((1. + fine).repeat(3).view(1, 48, 1, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        return F.conv2d(x.reshape(b * c, 1, h, w), self.waves.to(x.dtype), stride=4).reshape(b, 16 * c, h // 4, w // 4) * self.scale


class EvenPower(nn.Module):
    """Gives every value the same average power and an average of 0. Without this the later values faded to almost nothing.

    Batch normalisation (1502.03167) without its learned scale. Average and power are fixed after training, so nothing
    extra is sent. `frozen` keeps them fixed while a later stage trains.
    """

    def __init__(self, count):
        super().__init__()
        self.register_buffer('mean', torch.zeros(1, count, 1, 1))
        self.register_buffer('power', torch.ones(1, count, 1, 1))
        self.register_buffer('seen', torch.zeros(()))           # batches so far: the first ones count fully
        self.frozen = False

    def forward(self, v):
        with torch.autocast(v.device.type, enabled=False):
            v, mean, power = v.float(), self.mean, self.power
            if self.training and not self.frozen:
                mean, power = v.mean((0, 2, 3), keepdim=True), v.var((0, 2, 3), keepdim=True, unbiased=False)
                with torch.no_grad():
                    good = (torch.isfinite(mean) & torch.isfinite(power)).all()     # one bad half-precision step must not stay
                    share = good * (1 / (self.seen + 1)).clamp(min=.01)
                    self.mean.lerp_(mean.nan_to_num(0, 0, 0), share), self.power.lerp_(power.nan_to_num(0, 0, 0), share), self.seen.add_(good)
            return (v - mean) / (power + 1e-9).sqrt()


class ChannelMod(nn.Module):
    """Tells the encoder the SNR and the number of values it may send: one scale and one shift per feature channel.

    A very small version of the ModNets of SwinJSCC (2308.09361). Begins as "change nothing".
    """

    def __init__(self, *widths):
        super().__init__()
        self.widths, self.net = widths, nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 2 * sum(widths)))
        nn.init.zeros_(self.net[2].weight), nn.init.zeros_(self.net[2].bias)

    def forward(self, length, snr_db):
        """Returns one function per feature map."""
        parts = self.net(torch.stack([length.float() / MOST, snr_db.float() / 10], 1))[:, :, None, None].split([2 * w for w in self.widths], 1)
        return [lambda x, p=p: x * (1 + p.chunk(2, 1)[0]) + p.chunk(2, 1)[1] for p in parts]


class RobustMod(nn.Module):
    """One module for Channel ModNet and Rate ModNet, at the end of the encoder (their place in SwinJSCC, 2308.09361).

    For every patch it reads the features, the SNR and the size, and gives every feature its own scale. It never averages
    over the picture, so a big picture can be encoded in strips. Begins as "change nothing".
    """

    def __init__(self, dim):
        super().__init__()
        self.told = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 2 * dim))
        self.norm, self.read, self.scale = ChannelNorm(dim), nn.Conv2d(dim, dim, 1), nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.scale.weight), nn.init.zeros_(self.scale.bias)

    def forward(self, x, length, snr_db):
        grow, move = self.told(torch.stack([length.float() / MOST, snr_db.float() / 10], 1))[:, :, None, None].chunk(2, 1)
        return x * (1 + self.scale(F.gelu(self.read(self.norm(x)) * (1 + grow) + move)))


def swins(dim, heads, count, grow):
    return nn.Sequential(*(SwinBlock(dim, heads, 0 if i % 2 == 0 else WINDOW // 2, grow) for i in range(count)))


def chosen(dim, blocks):
    """Blocks picked by the search in nas.py, in order: (kind, grow, shift), for example ('swin', 1, 4) or ('conv', 1, 0)."""
    return nn.Sequential(*(SwinBlock(dim, dim // 32, shift, grow) if kind == 'swin' else LightConv(dim, grow) for kind, grow, shift in blocks))


def enlarge(a, b):
    return nn.Sequential(nn.Conv2d(a, 4 * b, 1), nn.PixelShuffle(2))


def flat(value, like):
    """One number per picture -> a constant map with the size of `like`. A map per patch is only enlarged."""
    if value.dim() == 4:
        return F.interpolate(value.to(like.dtype), like.shape[-2:], mode='nearest')
    return value.view(-1, 1, 1, 1).to(like.dtype).expand(-1, 1, *like.shape[-2:])


class Encoder(nn.Module):
    """Options, each kept only if a run shows that it helps: wavelet (kept), even power, mod, robust, and the shape:
    widths of the three stages (the last one a multiple of 32), and the number of blocks in the last stage, Swin or light conv.
    `blocks` can also be a list, to build a winner of nas.py: see chosen().
    One width instead of three: all the work happens on 16x16 patches. That is about 4 times faster on a 4K picture."""

    def __init__(self, wavelet=False, even=False, mod=False, robust=False, widths=(48, 96, 160), blocks=2, swin=True):
        super().__init__()
        *early, c = widths
        last = chosen(c, blocks) if not isinstance(blocks, int) else swins(c, c // 32, blocks, 2) if swin else nn.Sequential(*(LightConv(c, 2) for _ in range(blocks)))
        self.head = nn.Sequential(ChannelNorm(c), nn.Conv2d(c, MOST, 1))
        self.mod = ChannelMod(*widths[-2:]) if mod else None
        self.robust = RobustMod(c) if robust else None
        self.even = EvenPower(MOST) if even else nn.Identity()
        if not early:
            self.stage1 = nn.Sequential(Wavelet(), nn.PixelUnshuffle(4)) if wavelet else nn.PixelUnshuffle(16)
            self.stage2, self.stage3 = nn.Identity(), nn.Sequential(nn.Conv2d(768, c, 1), last)
            return
        a, b = early
        self.stage1 = nn.Sequential(Wavelet() if wavelet else nn.PixelUnshuffle(4), nn.Conv2d(48, a, 1), LightConv(a, 2), LightConv(a, 2))
        self.stage2 = nn.Sequential(nn.Conv2d(a, b, 2, 2), LightConv(b, 2), LightConv(b, 2))
        self.stage3 = nn.Sequential(nn.Conv2d(b, c, 2, 2), last)

    def forward(self, x, length, snr_db):
        """x: 0 to 1. length and snr_db: one number per picture. Returns all 128 values of every patch."""
        same = lambda t: t
        middle, late = ([same, same] + (self.mod(length, snr_db) if self.mod else []))[-2:]
        x = late(self.stage3(middle(self.stage2(self.stage1(x - .5)))))
        return self.even(self.head(self.robust(x, length, snr_db) if self.robust else x))


class Decoder(nn.Module):
    """The standard sizes are V1 and V2. The receiver is a base station, so V3 makes it wider and deeper (HEAVY)."""
    HEAVY = {'widths': (512, 384, 192), 'blocks': (12, 6, 4)}

    def __init__(self, told_size=False, values=MOST, widths=(384, 256, 160), blocks=(6, 4, 2)):
        super().__init__()
        self.told_size, (a, b, c) = told_size, widths
        self.start, self.a = nn.Conv2d(values + 1 + told_size, a, 1), swins(a, a // 32, blocks[0], 4)
        self.up1, self.b = enlarge(a, b), swins(b, b // 32, blocks[1], 4)
        self.up2, self.c = enlarge(b, c), swins(c, c // 32, blocks[2], 4)
        self.up3, self.d = enlarge(c, 64), nn.Sequential(LightConv(64, 2), LightConv(64, 2))
        self.finish = nn.Sequential(nn.Conv2d(64, 12, 3, padding=1), nn.PixelShuffle(2))

    def forward(self, received, snr_db, length=None):
        """received: B x values x h x w, unsent values are 0. length: per picture, or per patch if a map was sent. Returns x0 and features for the generator."""
        told = [flat(snr_db / 10, received)] + ([flat(length / MOST, received)] if self.told_size else [])
        z = self.a(self.start(torch.cat([received, *told], 1)))
        z = self.c(self.up2(self.b(self.up1(z))))
        return self.finish(self.d(self.up3(z))) + .5, z


class Generator(nn.Module):
    NOISE = 8

    def __init__(self, dim=128, blocks=8, z=160):
        super().__init__()
        self.start = nn.Conv2d(48 + z + 1 + self.NOISE + 1, dim, 1)
        self.body, self.finish = nn.Sequential(*(LightConv(dim, 4) for _ in range(blocks))), nn.Conv2d(dim, 48, 3, padding=1)
        nn.init.zeros_(self.finish.weight), nn.init.zeros_(self.finish.bias)        # begins as "add nothing"

    def forward(self, x0, z, length, snr_db, noise=None):
        """Everything it reads is already at the receiver. Returns the texture only: final picture = x0 + strength * texture."""
        noise = torch.randn(len(x0), self.NOISE, *z.shape[-2:], device=z.device, dtype=z.dtype) if noise is None else noise
        inputs = [F.pixel_unshuffle(x0 - .5, 4), z, flat(length / MOST, z), noise, flat(snr_db / 10, z)]
        return F.pixel_shuffle(self.finish(self.body(self.start(torch.cat(inputs, 1)))), 4)


class Judge(nn.Module):
    """Sees a picture beside its faithful version. One answer per small area."""

    def __init__(self, dim=64):
        super().__init__()
        norm, sizes = nn.utils.parametrizations.spectral_norm, (3 + 3, dim, 2 * dim, 4 * dim, 8 * dim)
        layers = [m for i, (a, b) in enumerate(zip(sizes, sizes[1:]))
                  for m in (norm(nn.Conv2d(a, b, 4, 2 if i < 3 else 1, 1)), nn.LeakyReLU(.2))]
        self.net = nn.Sequential(*layers, norm(nn.Conv2d(sizes[-1], 1, 4, 1, 1)))

    def forward(self, picture, x0):
        return self.net(torch.cat([picture * 2 - 1, x0 * 2 - 1], 1))


def cost(network, *inputs):
    """Multiply-adds in G, counted while running once: convolutions, linear layers and attention."""
    total, hooks = [0], []

    def count(m, i, o):
        if isinstance(m, nn.Conv2d):
            total[0] += o.numel() // len(o) * m.weight[0].numel()
        elif isinstance(m, nn.Linear):
            total[0] += o.numel() * m.in_features
        else:
            total[0] += 2 * i[0].shape[-2:].numel() * WINDOW ** 2 * i[0].shape[1]
    for m in network.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, SwinBlock)):
            hooks.append(m.register_forward_hook(count))
    with torch.inference_mode():
        network(*inputs)
    for h in hooks:
        h.remove()
    return total[0] / 1e9
