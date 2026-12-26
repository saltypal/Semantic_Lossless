"""LINK: base values and hint values become complex symbols, cross a noisy channel once, and are unpacked."""
import numpy as np


def send(base, hint):
    """Two real values make one complex symbol. The base is scaled to average power 1 per symbol."""
    v = base.ravel() / np.sqrt((base ** 2).mean() * 2)
    if hint is not None:
        v = np.concatenate([v, hint.ravel() / np.sqrt(2)])
    return v[0::2] + 1j * v[1::2]


def awgn(s, snr_db, rng):
    """SNR is average symbol power over noise power, measured on what is really sent."""
    p = (np.abs(s) ** 2).mean() * 10 ** (-snr_db / 10)
    return s + np.sqrt(p / 2) * (rng.normal(size=s.shape) + 1j * rng.normal(size=s.shape))


def receive(y, patches, C, n_hint, rms):
    """rms: SwinJSCC's decoder expects the picture's own average power. The authors' code gives that one number to the
    receiver for free, so we do the same here. It is not counted. SALT-JSCC itself must not need it."""
    v = np.stack([y.real, y.imag], 1).ravel() * np.sqrt(2)
    base = v[: patches * C].reshape(patches, C) * rms
    return base, (v[patches * C:].reshape(patches, n_hint) if n_hint else None)
