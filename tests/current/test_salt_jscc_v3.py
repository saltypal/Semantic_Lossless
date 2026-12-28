"""SALT-JSCC V3 (light encoder, map, heavy decoder) on the CPU with random weights. Checks the plumbing, not picture quality."""
import contextlib
import json
import sys
import types

import pytest

torch = pytest.importorskip('torch')

from test_salt_jscc import data, small                                    # noqa: F401  (data is a fixture)

from src.algorithms.salt_jscc import evaluate, light, train as training, train_tpu
from src.algorithms.salt_jscc.data import Pictures
from src.algorithms.salt_jscc.light import LEVELS, VALUES, LightEncoder, LocalResponse, lengths, map_values, share_out
from src.algorithms.salt_jscc.link import keep, pack, scale, unpack
from src.algorithms.salt_jscc.model import LENGTHS, cost
from src.algorithms.salt_jscc.system import Base, Salt, load

V3 = {'light': {'width': 64, 'early': 1, 'late': ['conv', 'swin']}, 'map': True}           # small, to keep the tests quick
SET = 'encoder=' + json.dumps(V3)
at = lambda n=64, snr=10.: (torch.tensor([n]), torch.tensor([float(snr)]))
guess = lambda b=2, h=8, w=12: -4 + 2 * torch.randn(b, 1, h, w) - torch.cat([torch.zeros(b, 1, h, w), torch.rand(b, 3, h, w)], 1).cumsum(1)


def test_encoder_is_lighter_than_lajscc():
    whole = {'light': {}, 'map': True}
    base = Base(whole).eval()
    x = torch.rand(1, 3, 512, 768)
    work = 2 * (cost(base.encoder, x, *at()) + cost(base.planner, torch.rand(1, 256, 32, 48), *at()))      # 1 multiply-add = 2 FLOPs
    assert work < 9                                     # LAJSCC about 11.3 (half of its published 11.33 G multiply-adds), SwinJSCC 206.5


@pytest.mark.parametrize('snr', [1., 10.])
@pytest.mark.parametrize('n', LENGTHS.values())
def test_the_map_never_spends_more_than_the_budget(n, snr):
    torch.manual_seed(n)
    length, told = torch.tensor([n, n]), torch.tensor([snr, snr])
    level, sent = share_out(guess(), length, told)
    per_patch = lengths(level, length)
    assert per_patch.shape == (2, 1, 16, 24) and per_patch.max() <= VALUES and (per_patch % 2 == 0).all()
    assert (per_patch.mean((1, 2, 3)) + sent * map_values(told) <= n + 1e-3).all()
    assert (per_patch[:, :, ::2, ::2] == per_patch[:, :, 1::2, 1::2]).all()


def test_the_map_finds_the_best_split_and_gives_more_to_hard_blocks():
    torch.manual_seed(1)
    g = guess(1, 2, 3)
    level, sent = share_out(g, *at(64))
    error, sizes, budget = g.exp()[0].flatten(1), torch.tensor(LEVELS) * 64, 64 - float(map_values(torch.tensor([10.])))
    every = torch.cartesian_prod(*[torch.arange(4)] * 6)                                   # all 4096 splits
    allowed = sizes[every].mean(1) <= budget
    best = error[every, torch.arange(6)].mean(1)[allowed].min()
    mine = error.gather(0, level.flatten()[None]).mean()
    assert sent and mine <= error[1].mean() and mine <= 1.15 * best                          # one price cannot always use the last few values
    hard = torch.full((1, 4, 8, 8), -9.) - torch.arange(4).view(1, 4, 1, 1) * .5
    hard[:, :, :2, :4] += 5                                                                  # one eighth of the picture is hard
    level, _ = share_out(hard, *at(64))
    assert level[:, :, :2, :4].min() == 3 and level[:, :, 2:].float().mean() < 1


def test_no_map_is_sent_when_it_does_not_pay():
    level, sent = share_out(torch.full((1, 4, 8, 8), -5.) - torch.arange(4).view(1, 4, 1, 1) * .3, *at(64))
    assert not sent and (level == 1).all()


def test_sending_with_a_map_is_the_same_as_the_shortcut_used_in_training():
    n = lengths(torch.randint(0, 4, (1, 1, 4, 8)), torch.tensor([64]))
    values = torch.randn(1, VALUES, 8, 16)
    sent = scale(values, keep(n, values))
    air = pack(sent, n)
    assert len(air) == int(n.sum()) // 2 and abs(float(air.abs().square().mean()) - 1) < 1e-4
    assert torch.allclose(unpack(air, 128, 256, n, VALUES), sent, atol=1e-6)


def test_a_patch_may_be_sent_with_more_strength():
    """In V2 a layer norm after RobustMod undid this."""
    torch.manual_seed(0)
    e, x = LightEncoder(**V3['light']).eval(), torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        before = e(x, *at())[0]
        e.robust.scale.bias.fill_(1.)                       # doubles every feature
        assert torch.allclose(e(x, *at())[0] - e.values.bias.view(1, -1, 1, 1), 2 * (before - e.values.bias.view(1, -1, 1, 1)), atol=1e-4)


def test_a_picture_can_be_encoded_in_strips():
    torch.manual_seed(0)
    e, x = LightEncoder(64, 1, ['conv', 'conv']).eval(), torch.rand(1, 3, 768, 128)
    for m in e.modules():
        if isinstance(m, LocalResponse):
            torch.nn.init.normal_(m.gain)
    with torch.no_grad():
        assert torch.allclose(e(x, *at())[0][:, :, 20:28], e(x[:, :, 128:640], *at())[0][:, :, 12:20], atol=1e-4)


def test_the_planner_learns_the_true_error_and_does_not_disturb_the_encoder():
    torch.manual_seed(0)
    base, x = Base(V3).train(), torch.rand(2, 3, 128, 128)
    x0, _ = base(x, torch.tensor([32, 128]), torch.tensor([10., 10.]))
    (base.guess - light.block_error(x0.detach(), x)).square().mean().backward()
    assert base.planner.look[-1].weight.grad.abs().sum() > 0 and base.encoder.values.weight.grad is None
    training.psnr_loss(base(x, torch.tensor([32, 128]), torch.tensor([10., 10.]))[0], x).backward()
    assert base.encoder.fine[0].spread.weight.grad.abs().sum() > 0


def test_training_the_gan_and_the_final_test(data, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'looks_distance', lambda net, device: lambda a, b: (a - b).square().mean((1, 2, 3), keepdim=True))
    training.train('base', data, tmp_path / 'base', small('base', SET))
    training.train('base', data, tmp_path / 'next', small('base', SET), tmp_path / 'base/model.pt')         # the next, harder schedule
    training.train('gan', data, tmp_path / 'gan', small('gan'), tmp_path / 'next/model.pt')
    model = load(tmp_path / 'gan/model.pt')
    assert model.base.settings == V3
    with torch.no_grad():
        model.base.planner.look[-1].weight.normal_(std=2.)                                   # a map that is really used
    rows = evaluate.test(model, Pictures(data / 'kodak'), torch.device('cpu'), [1, 10], 1)
    assert all(r['symbols'] <= 256 * 384 * 3 / int(r['ratio'][2:]) + 1 for r in rows) and 'final_psnr' in rows[0]


def test_heavy_decoder_and_gan_fit_together():
    model = Salt('gan', {**V3, 'heavy': True}).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 3, 128, 128), *at())['final'].shape == (1, 3, 128, 128)


def test_half_precision():
    torch.manual_seed(0)
    base, x = Base(V3).eval(), torch.rand(1, 3, 256, 256)
    out = []
    for kind in (None, torch.bfloat16):
        with torch.inference_mode(), torch.autocast('cpu', kind or torch.bfloat16, enabled=kind is not None):
            out.append(base(x, *at(), generator=torch.Generator().manual_seed(0))[0])
    assert (out[0] - out[1]).abs().max() < .05


def test_tpu_training_with_a_stand_in_for_the_tpu_library(data, tmp_path, monkeypatch):
    """Runs every line of train_tpu.py on the processor. It cannot show that the real compiler accepts the network."""
    module = lambda name, **k: monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**k)) or sys.modules[name]
    xm = module('torch_xla.core.xla_model', xla_device=lambda: torch.device('cpu'), mark_step=lambda: None, reduce_gradients=lambda o: None,
                set_rng_state=lambda seed, device: torch.manual_seed(seed), all_reduce=lambda how, x: x, rendezvous=lambda name: None)
    metrics = module('torch_xla.debug.metrics', metric_data=lambda name: (3,))
    runtime = module('torch_xla.runtime', global_ordinal=lambda: 0, world_size=lambda: 1, device_type=lambda: 'none')
    module('torch_xla', sync=lambda: None, core=types.SimpleNamespace(xla_model=xm), debug=types.SimpleNamespace(metrics=metrics), runtime=runtime)
    module('torch_xla.core', xla_model=xm), module('torch_xla.debug', metrics=metrics)
    real = torch.autocast
    adam = torch.optim.AdamW                                # `capturable` is only allowed on a real accelerator
    monkeypatch.setattr(torch.optim, 'AdamW', lambda p, lr, capturable, **k: adam(p, lr, **k))
    monkeypatch.setattr(torch, 'autocast', lambda device, *a, **k: contextlib.nullcontext() if device == 'xla' else real(device, *a, **k))
    train_tpu.work(0, data, tmp_path / 'one', small('base', SET), None, 1.)
    train_tpu.work(0, data, tmp_path / 'two', small('base', SET, 'odds=[0,0,0,1]'), None, 1., tmp_path / 'one/model.pt')
    log = [json.loads(line) for line in (tmp_path / 'two/log.jsonl').read_text().splitlines()]
    assert any('validation' in r for r in log) and log[-1]['finished'] and load(tmp_path / 'two/model.pt').base.settings == V3
    train_tpu.work(0, data, tmp_path / 'part', small('base', SET), None, 0.)                 # stops at the first look at the clock
    train_tpu.work(0, data, tmp_path / 'rest', small('base', SET), tmp_path / 'part/last.pt', 1.)
    a, b = (torch.load(tmp_path / k / 'model.pt', weights_only=True)['model'] for k in ('one', 'rest'))
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
