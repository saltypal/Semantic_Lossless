"""Quick checks, no trained models needed:  python test_prototype.py"""
import numpy as np
from hint import N_HINT, features, strength, to_freq, to_image
from link import awgn, receive, send

rng = np.random.default_rng(0); H, W, C = 128, 256, 64; x = rng.uniform(0, 255, (H, W, 3)); n = H * W // 256

def test_transform_is_exact(): assert np.abs(to_image(to_freq(x), H, W) - x).max() < 1e-9
def test_transform_keeps_energy(): assert np.isclose((to_freq(x) ** 2).sum(), (x ** 2).sum())
def test_hint_size(): assert strength(to_freq(x)).shape == (n, N_HINT) and features(x).shape == (n, 9)

def test_symbols_are_counted_exactly():
    s = send(rng.normal(size=(n, C)), rng.normal(size=(n, N_HINT)))
    assert len(s) == n * (C + N_HINT) / 2 and np.isclose((np.abs(s[: n * C // 2]) ** 2).mean(), 1)

def test_nothing_is_lost_without_noise():
    b, h = 3 * rng.normal(size=(n, C)), rng.normal(size=(n, N_HINT)); b2, h2 = receive(send(b, h), n, C, N_HINT, np.sqrt((b ** 2).mean()))
    assert np.allclose(b, b2) and np.allclose(h, h2)

def test_noise_level():
    s = np.ones(200000, complex); e = awgn(s, 10, rng) - s
    assert abs((np.abs(e) ** 2).mean() - 0.1) < 0.002

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok  ", k)
