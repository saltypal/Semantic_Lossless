"""The five networks of SALT-JSCC V1.

device    Encoder     picture -> base values (the first 28, 60, 92 or 124 per 16x16 patch are sent)
          Hyperprior  picture -> hint (4 values per patch: how strong the lost detail is)
receiver  Decoder     base -> faithful picture x0
          Generator   x0 + hint -> texture; final picture = x0 + strength * texture
training  Judge       tells real pictures from generated ones

Swin blocks: Swin Transformer (2103.14030), used for JSCC by SwinJSCC (2308.09361).
Light conv blocks: ConvNeXt style (2201.03545). Hyperprior: Balle 2018 (1802.01436).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

HINT = 4                                            # hint values per 16x16 patch
LENGTHS = {48: 28, 24: 60, 16: 92, 12: 124}         # total ratio 1/48 ... 1/12 -> base values per patch, beside a hint
NO_HINT = {r: n + HINT for r, n in LENGTHS.items()}  # the same totals without a hint, for the fair comparison
MOST = max(NO_HINT.values())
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


class WideBlock(SwinBlock):
    """A window that sees itself sharply and its surroundings coarsely.

    Beside its own 64 places, every 8x8 window also looks at a quarter-size copy (4x4) of the 16x16 area around
    it. So it reaches neighbours in one step, without shifting. The idea is that of the Focal Transformer (2107.00641).
    """

    def __init__(self, dim, heads, grow):
        super().__init__(dim, heads, 0, grow)
        self.around = nn.Parameter(nn.init.trunc_normal_(torch.zeros(heads, WINDOW ** 2, 16), std=.02))

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm1(x.permute(0, 2, 3, 1))
        coarse = F.pad(F.avg_pool2d(y.permute(0, 3, 1, 2), 4), (1, 1, 1, 1), mode='replicate')
        coarse = coarse.unfold(2, 4, 2).unfold(3, 4, 2).permute(0, 2, 3, 4, 5, 1).reshape(-1, 16, c)
        both = self.qkv(torch.cat([self._split(y), coarse], 1)).view(len(coarse), WINDOW ** 2 + 16, 3, self.heads, c // self.heads)
        q, k, v = both.permute(2, 0, 3, 1, 4)
        bias = torch.cat([self.place[self.apart].permute(2, 0, 1), self.around], 2)[None]
        y = F.scaled_dot_product_attention(q[:, :, :WINDOW ** 2], k, v, attn_mask=bias.to(q.dtype))
        x = x.permute(0, 2, 3, 1) + self._join(self.out(y.transpose(1, 2).reshape(-1, WINDOW ** 2, c)), h, w)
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


def swins(dim, heads, count, grow, wide=False):
    return nn.Sequential(*(WideBlock(dim, heads, grow) if wide else SwinBlock(dim, heads, 0 if i % 2 == 0 else WINDOW // 2, grow)
                           for i in range(count)))


def enlarge(a, b):
    return nn.Sequential(nn.Conv2d(a, 4 * b, 1), nn.PixelShuffle(2))


def flat(value, like):
    """One number per picture -> a constant map with the size of `like`."""
    return value.view(-1, 1, 1, 1).to(like.dtype).expand(-1, 1, *like.shape[-2:])


class Encoder(nn.Module):
    """wavelet and wide are two optional ways to take in the picture better. Short runs decide whether they stay."""

    def __init__(self, wavelet=False, wide=False):
        super().__init__()
        self.stage1 = nn.Sequential(Wavelet() if wavelet else nn.PixelUnshuffle(4), nn.Conv2d(48, 48, 1), LightConv(48, 2), LightConv(48, 2))
        self.stage2 = nn.Sequential(nn.Conv2d(48, 96, 2, 2), LightConv(96, 2), LightConv(96, 2))
        self.stage3 = nn.Sequential(nn.Conv2d(96, 160, 2, 2), swins(160, 5, 2, 2, wide))
        self.head = nn.Sequential(ChannelNorm(160), nn.Conv2d(160, MOST, 1))

    def forward(self, x):
        """x: 0 to 1. Returns the base values and the features the hyperprior also uses."""
        features = self.stage3(self.stage2(self.stage1(x - .5)))
        return self.head(features), features


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.start, self.a = nn.Conv2d(MOST + 1, 384, 1), swins(384, 12, 6, 4)
        self.up1, self.b = enlarge(384, 256), swins(256, 8, 4, 4)
        self.up2, self.c = enlarge(256, 160), swins(160, 5, 2, 4)
        self.up3, self.d = enlarge(160, 64), nn.Sequential(LightConv(64, 2), LightConv(64, 2))
        self.finish = nn.Sequential(nn.Conv2d(64, 12, 3, padding=1), nn.PixelShuffle(2))

    def forward(self, received, snr_db):
        """received: B x 128 x h x w, unsent values are 0. Returns x0 and features for the generator."""
        z = self.a(self.start(torch.cat([received, flat(snr_db / 10, received)], 1)))
        z = self.c(self.up2(self.b(self.up1(z))))
        return self.finish(self.d(self.up3(z))) + .5, z


class Hyperprior(nn.Module):
    """Predicts, from the original alone, the log strength of the detail that the base will lose."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(768 + 160 + 1, 128, 1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1, groups=128),
                                 nn.GELU(), nn.Conv2d(128, HINT, 1))
        self.register_buffer('mean', torch.zeros(HINT))         # fixed after training; known to both sides
        self.register_buffer('std', torch.ones(HINT))

    def forward(self, x, features, length):
        return self.net(torch.cat([F.pixel_unshuffle(x - .5, 16), features, flat(length / MOST, features)], 1))

    def to_link(self, hint):
        return ((hint - self.mean.view(-1, 1, 1)) / self.std.view(-1, 1, 1)).clamp(-3, 3)

    def from_link(self, value, snr_db):
        snr = 10 ** (snr_db.view(-1, 1, 1, 1) / 10)             # trust a noisy value less: pull it to the average
        return value * snr / (1 + snr) * self.std.view(-1, 1, 1) + self.mean.view(-1, 1, 1)


class Generator(nn.Module):
    NOISE = 8

    def __init__(self, dim=128, blocks=8, use_hint=True):
        super().__init__()
        self.use_hint = use_hint
        self.start = nn.Conv2d(48 + 160 + HINT + self.NOISE + 1, dim, 1)
        self.body, self.finish = nn.Sequential(*(LightConv(dim, 4) for _ in range(blocks))), nn.Conv2d(dim, 48, 3, padding=1)
        nn.init.zeros_(self.finish.weight), nn.init.zeros_(self.finish.bias)        # begins as "add nothing"

    def forward(self, x0, z, hint, snr_db, noise=None):
        """Returns the texture only. Final picture = x0 + strength * texture."""
        noise = torch.randn(len(x0), self.NOISE, *z.shape[-2:], device=z.device, dtype=z.dtype) if noise is None else noise
        hint = F.interpolate(hint, scale_factor=4, mode='bilinear') / 5 if self.use_hint else z.new_zeros(len(z), HINT, *z.shape[-2:])
        inputs = [F.pixel_unshuffle(x0 - .5, 4), z, hint, noise, flat(snr_db / 10, z)]
        return F.pixel_shuffle(self.finish(self.body(self.start(torch.cat(inputs, 1)))), 4)


class Judge(nn.Module):
    """Sees a picture beside its faithful version and the hint. One answer per small area."""

    def __init__(self, dim=64):
        super().__init__()
        norm, sizes = nn.utils.parametrizations.spectral_norm, (3 + 3 + HINT, dim, 2 * dim, 4 * dim, 8 * dim)
        layers = [m for i, (a, b) in enumerate(zip(sizes, sizes[1:]))
                  for m in (norm(nn.Conv2d(a, b, 4, 2 if i < 3 else 1, 1)), nn.LeakyReLU(.2))]
        self.net = nn.Sequential(*layers, norm(nn.Conv2d(sizes[-1], 1, 4, 1, 1)))

    def forward(self, picture, x0, hint):
        return self.net(torch.cat([picture * 2 - 1, x0 * 2 - 1, F.interpolate(hint, scale_factor=16) / 5], 1))


class Bands(nn.Module):
    """Log strength of coarse, medium and fine brightness detail and of colour detail, per 16x16 patch.

    A fixed 8x8 frequency transform. Same definition as experiments/salt_jscc_v1_prototype/hint.py.
    """

    def __init__(self):
        super().__init__()
        k = torch.arange(8.)
        t = math.sqrt(2 / 8) * torch.cos(math.pi * (2 * k[None] + 1) * k[:, None] / 16)
        t[0] /= math.sqrt(2)
        colour = F.normalize(torch.tensor([[1., 1, 1], [1, 0, -1], [1, -2, 1]]), dim=1)
        f = k[:, None] + k[None]
        bright = torch.where(f < 3, 0, torch.where(f < 7, 1, 2)).flatten()
        self.register_buffer('colour', colour[:, :, None, None], persistent=False)
        self.register_buffer('waves', torch.einsum('ai,bj->abij', t, t).reshape(64, 1, 8, 8), persistent=False)
        self.register_buffer('share', torch.stack([(bright == b).float() / (bright == b).sum() for b in range(3)]), persistent=False)

    def forward(self, x):
        """x: picture or difference on a 0 to 1 scale -> B x 4 x H/16 x W/16."""
        b, _, h, w = x.shape
        with torch.autocast(x.device.type, enabled=False):          # the squares are too large for half precision
            c = F.conv2d(x.float() * 255, self.colour).reshape(3 * b, 1, h, w)
            e = F.conv2d(c, self.waves, stride=8).square().view(b, 3, 64, h // 8, w // 8)
            e = torch.cat([torch.einsum('bfhw,kf->bkhw', e[:, 0], self.share), e[:, 1:].mean((1, 2))[:, None]], 1)
            return torch.log(F.avg_pool2d(e, 2) + .05)


def cost(network, *inputs):
    """Multiply-adds in G, counted while running once: convolutions, linear layers and attention."""
    total, hooks = [0], []

    def count(m, i, o):
        if isinstance(m, nn.Conv2d):
            total[0] += o.numel() // len(o) * m.weight[0].numel()
        elif isinstance(m, nn.Linear):
            total[0] += o.numel() * m.in_features
        else:
            total[0] += 2 * i[0].shape[-2:].numel() * (WINDOW ** 2 + 16 * isinstance(m, WideBlock)) * i[0].shape[1]
    for m in network.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, SwinBlock)):
            hooks.append(m.register_forward_hook(count))
    with torch.inference_mode():
        network(*inputs)
    for h in hooks:
        h.remove()
    return total[0] / 1e9
