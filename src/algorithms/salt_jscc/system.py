"""All parts joined: from a picture, over the link, to the faithful and the final picture."""
from __future__ import annotations

import torch
from torch import nn

from .link import channel, keep, scale
from .model import Bands, Decoder, Encoder, Generator, Hyperprior


class Base(nn.Module):
    """Swin encoder, link, Swin decoder. Everything else is added on top of this and leaves it unchanged."""

    def __init__(self, encoder=None):
        """encoder: options such as {'wavelet': True, 'wide': True}."""
        super().__init__()
        self.settings = dict(encoder or {})
        self.encoder, self.decoder = Encoder(**self.settings), Decoder()

    def forward(self, x, length, snr_db, fading=False, generator=None):
        """length and snr_db: one number per picture. Returns x0, decoder features, encoder features."""
        base, features = self.encoder(x)
        mask = keep(length, base)
        received = channel(scale(base, mask), snr_db, mask, fading, generator)
        x0, z = self.decoder(received, snr_db)
        return x0.float(), z, features


class Salt(nn.Module):
    """The whole system for testing and use."""

    def __init__(self, use_hint=True, stage='gan', encoder=None):
        super().__init__()
        self.stage, self.use_hint, self.base = stage, use_hint, Base(encoder)
        self.hyperprior = Hyperprior() if use_hint and stage != 'base' else None
        self.generator = Generator(use_hint=use_hint) if stage == 'gan' else None

    def forward(self, x, length, snr_db, strength=1., fading=False, generator=None):
        x0, z, features = self.base(x, length, snr_db, fading, generator)
        out = {'faithful': x0}
        hint = None
        if self.hyperprior is not None:
            sent = self.hyperprior.to_link(self.hyperprior(x, features, length).float())
            out['hint'] = hint = self.hyperprior.from_link(channel(sent, snr_db, 1., fading, generator), snr_db)
        if self.generator is not None:
            noise = torch.randn(len(x), Generator.NOISE, *z.shape[-2:], device=x.device, generator=generator)
            out['final'] = x0 + strength * self.generator(x0, z, hint, snr_db, noise).float()
        return out


def load(path, device='cpu'):
    """A finished model.pt -> Salt, ready to use."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = Salt(state['use_hint'], state['stage'], state['encoder'])
    model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval().requires_grad_(False)


def missing_strength(bands: Bands, base: Base, x, length):
    """What the hyperprior must learn to predict: the strength of what the base loses on a very clean channel."""
    clean = torch.full((len(x),), 15., device=x.device)
    values, _ = base.encoder(x)
    mask = keep(length, values)
    return bands(x - base.decoder(scale(values, mask), clean)[0].float())
