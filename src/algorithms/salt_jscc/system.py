"""All parts joined: from a picture, over the link, to the faithful and the final picture."""
from __future__ import annotations

import torch
from torch import nn

from .link import channel, keep, scale
from .model import Decoder, Encoder, Generator
from .nas import SuperEncoder


class Base(nn.Module):
    """Swin encoder, link, Swin decoder. The GAN is added on top of this."""

    def __init__(self, encoder=None):
        """encoder: options such as {'wavelet': True, 'even': True}."""
        super().__init__()
        self.settings = dict(encoder or {})
        whole = bool(self.settings.get('super'))        # every design at once, for the architecture search in nas.py
        self.encoder, self.decoder = SuperEncoder() if whole else Encoder(**self.settings), Decoder(whole or bool(self.settings.get('robust')))
        self.probe = None

    def forward(self, x, length, snr_db, fading=False, generator=None, told=None):
        """length and snr_db: one number per picture. told: the SNR that both sides believe, if it is not the true one.
        Returns x0 and the decoder features."""
        told = snr_db if told is None else told
        values = self.encoder(x, length, told)
        mask = keep(length, values)
        sent = scale(values, mask)
        if self.probe is not None and self.training:    # only in training: can one plain layer read the picture from the values?
            self.guess = nn.functional.pixel_shuffle(self.probe(sent), 16).float() + .5
        received = channel(sent, snr_db, mask, fading, generator)
        x0, z = self.decoder(received, told, length)
        return x0.float(), z


def grow(new, old):
    """Puts a trained Swin into one that also has RobustMod and a decoder that is told the size. It starts with the same pictures."""
    state, first = dict(old.state_dict()), 'decoder.start.weight'
    if new.decoder.told_size and not old.decoder.told_size:
        state[first] = torch.cat([state[first], torch.zeros_like(state[first][:, :1])], 1)
    missing, extra = new.load_state_dict(state, strict=False)
    if extra or any(not k.startswith('encoder.robust.') for k in missing):
        raise SystemExit(f'The two Swins differ in more than RobustMod: {missing[:3]} {extra[:3]}')
    return new


class Salt(nn.Module):
    """The whole system for training, testing and use."""

    def __init__(self, stage='gan', encoder=None):
        super().__init__()
        self.stage, self.base = stage, Base(encoder)
        self.generator = Generator() if stage != 'base' else None

    def forward(self, x, length, snr_db, strength=1., fading=False, generator=None, told=None):
        x0, z = self.base(x, length, snr_db, fading, generator, told)
        out = {'faithful': x0}
        if self.generator is not None:
            noise = torch.randn(len(x), Generator.NOISE, *z.shape[-2:], device=x.device, generator=generator)
            out['texture'] = self.generator(x0, z, length, snr_db if told is None else told, noise).float()
            out['final'] = x0 + strength * out['texture']
        return out


def load(path, device='cpu'):
    """A finished model.pt -> Salt, ready to use. Models with a hint (before 2026-12-27) need the code of commit d8cc00f."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = Salt(state['stage'], state['encoder'])
    model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval().requires_grad_(False)
