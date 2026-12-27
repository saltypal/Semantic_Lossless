"""SALT-JSCC V1 on the CPU with random weights. These tests check the plumbing, not picture quality."""
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip('torch')

from src.algorithms.salt_jscc import evaluate, nas, prepare_data, search, train as training
from src.algorithms.salt_jscc.data import Crops, Pictures, whole
from src.algorithms.salt_jscc.link import channel, keep, pack, scale, symbols, unpack
from src.algorithms.salt_jscc.model import LENGTHS, MOST, Encoder, EvenPower, SwinBlock, Wavelet, cost
from src.algorithms.salt_jscc.system import Base, Salt, grow, load
from src.algorithms.salt_jscc.unpack import unpack as unpack_tiles

ROOT = Path(__file__).resolve().parents[2]


def photo(seed, h=300, w=400):
    small = np.random.default_rng(seed).integers(0, 255, (h // 20, w // 20, 3), np.uint8)
    return Image.fromarray(small).resize((w, h), Image.BICUBIC)


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    """Fake archives in the shape of the real ones, prepared by the real script."""
    root = tmp_path_factory.mktemp('salt')
    source, flickr = root / 'source', root / 'Flickr2K'
    (source / 'Kodak').mkdir(parents=True), (source / 'archives').mkdir(), flickr.mkdir()
    photo(0).save(source / 'Kodak/kodim01.png')
    for i in range(6):
        photo(100 + i).save(flickr / f'{i:06d}.png')
    for k, name in enumerate(['clic2021_image_test', *prepare_data.TRAIN]):
        with zipfile.ZipFile(source / f'archives/{name}.zip', 'w') as z:
            picture = root / 'one.png'
            photo(10 + k, 600, 1100).save(picture), z.write(picture, f'{name}/a.png')
            if name == 'DIV2K_train_HR':
                photo(0).save(picture), z.write(picture, f'{name}/copy_of_kodak.png')
                photo(50, 100, 100).save(picture), z.write(picture, f'{name}/tiny.png')
    argv, sys.argv = sys.argv, ['x', 'main', '--out', str(root / 'data'), '--flickr', str(flickr), '--local', str(source),
                                '--scratch', str(root / 'scratch'), '--workers', '2', '--validation', '2']
    prepare_data.main()
    sys.argv[1] = 'flickr'
    prepare_data.main()
    sys.argv = argv
    return root / 'data'


NEW = {'wavelet': True, 'even': True, 'mod': True}
at = lambda n=64, snr=10.: (torch.tensor([n]), torch.tensor([float(snr)]))


def test_symbols_are_exact():
    for ratio in LENGTHS:
        assert symbols(512, 768, ratio) * ratio == 512 * 768 * 3 and LENGTHS[ratio] <= MOST


def test_device_is_as_light_as_designed():
    x = torch.rand(1, 3, 512, 768)
    assert cost(Encoder(**NEW).eval(), x, *at()) < 2.1
    assert cost(Encoder(**NEW, blocks=6).eval(), x, *at()) < 3.5


def test_one_width_works_on_patches_and_old_weights_still_fit():
    x = torch.rand(1, 3, 256, 384)
    for wavelet in (False, True):
        assert Encoder(wavelet, True, True, [160]).eval()(x, *at()).shape == (1, MOST, 16, 24)
    names = {k.split('.')[0] for k in Encoder(True).state_dict()}
    assert names == {'stage1', 'stage2', 'stage3', 'head'}


def test_robust_mod_joins_a_trained_swin_without_changing_it():
    torch.manual_seed(0)
    x, noise = torch.rand(1, 3, 128, 128), lambda: torch.Generator().manual_seed(0)
    old = Base({'wavelet': True, 'even': True, 'widths': [64]}).eval()
    new = grow(Base({**old.settings, 'robust': True}), old).eval()
    with torch.no_grad():
        assert torch.allclose(old(x, *at(), generator=noise())[0], new(x, *at(), generator=noise())[0], atol=1e-5)
        torch.nn.init.normal_(new.encoder.robust.scale.weight, std=.1)
        a = new.encoder(x, *at(64, 10))
        assert not torch.allclose(a, new.encoder(x, *at(64, 1))) and not torch.allclose(a, new.encoder(x, *at(128, 10)))
        torch.nn.init.normal_(new.decoder.start.weight)                 # the decoder is told the size too
        v = torch.randn(1, MOST, 8, 8)
        assert not torch.allclose(new.decoder(v, at()[1], at(32)[0])[0], new.decoder(v, at()[1], at(128)[0])[0])
    with pytest.raises(SystemExit):
        grow(Base({'wavelet': True, 'even': True, 'robust': True, 'widths': [96]}), Base({'even': True, 'widths': [96]}))


def test_both_sides_are_told_a_slightly_wrong_snr():
    o = training.options_for('base')
    n, snr, told = training.conditions(o, 5, 0, 200, 'cpu')
    assert set(n.tolist()) == set(LENGTHS.values()) and snr.min() < 0 and snr.max() > 15
    assert .5 < float((told - snr).abs().max()) <= 3.001
    base, x = Base({'even': True, 'robust': True, 'widths': [64]}).eval(), torch.rand(1, 3, 128, 128)
    go = lambda **k: base(x, *at(), generator=torch.Generator().manual_seed(0), **k)[0]
    assert torch.equal(go(), go(told=at()[1])) and not torch.equal(go(), go(told=at(64, 5)[1]))


def test_nas_shares_weights_and_really_builds_different_designs():
    torch.manual_seed(0)
    e, x = nas.SuperEncoder().eval(), torch.rand(1, 3, 128, 128)
    r, seen = __import__('random').Random(0), []
    with torch.no_grad():
        for _ in range(6):
            e.design = nas.random_design(r)
            seen.append(e(x, *at()))
        assert all(s.shape == (1, MOST, 8, 8) and s.isfinite().all() for s in seen)
        assert not any(torch.allclose(a, b) for i, a in enumerate(seen) for b in seen[:i])
        e.design = {'width': 160, 'blocks': [('swin', 2), ('swin', 2)]}
        full = e(x, *at())
        e.start.weight[160:] = 99                    # weights outside the design must not matter
        e.places[0].q.weight[:, 160:] = 99
        assert torch.equal(e(x, *at()), full)
        twin = Encoder(wavelet=True, robust=True, widths=[160]).eval()              # the same design as an ordinary encoder
        twin.stage1[0].scale.copy_(e.waves[0].scale)
        twin.stage3[0].weight.copy_(e.start.weight[:160]), twin.stage3[0].bias.copy_(e.start.bias[:160])
        for t, p in zip(twin.stage3[1], e.places):
            t.norm1.weight.copy_(p.swin.norm1.weight[:160]), t.norm2.weight.copy_(p.swin.norm2.weight[:160])
            t.qkv.weight.copy_(torch.cat([f.weight[:160, :160] for f in (p.q, p.k, p.v)])), t.qkv.bias.copy_(torch.cat([f.bias[:160] for f in (p.q, p.k, p.v)]))
            t.out.weight.copy_(p.swin.out.weight[:160, :160]), t.out.bias.copy_(p.swin.out.bias[:160]), t.place.copy_(p.swin.place[:, :5])
            t.mlp[0].weight.copy_(p.swin.mlp[0].weight[:320, :160]), t.mlp[0].bias.copy_(p.swin.mlp[0].bias[:320])
            t.mlp[2].weight.copy_(p.swin.mlp[2].weight[:160, :320]), t.mlp[2].bias.copy_(p.swin.mlp[2].bias[:160])
        twin.head[1].weight.copy_(e.head.weight[:, :160]), twin.head[1].bias.copy_(e.head.bias)
        a, b = twin(x, *at()), e(x, *at())
    print(twin.stage3[1][0].qkv.weight.shape, float((a - b).abs().max()))
    assert torch.allclose(a, b, atol=1e-4)


def test_the_detail_loss_reaches_the_encoder_and_leaves_no_trace(data, tmp_path):
    stage, x = training.BaseStage({**small('base'), 'detail': .3}, 'cpu', None), torch.rand(2, 3, 128, 128)
    net = stage.nets['main'].train()
    probe = net(x, torch.tensor([32, 128]), torch.tensor([10., 10.])) and training.psnr_loss(net.guess, x)
    probe.backward()
    assert net.encoder.head[1].weight.grad.abs().sum() > 0 and net.decoder.start.weight.grad is None
    training.train('base', data, tmp_path / 'detail', small('base', 'detail=0.3'))
    assert load(tmp_path / 'detail/model.pt').base.probe is None


def test_nas_winner_alone_is_the_same_network_as_inside_the_shared_one():
    from src.algorithms.salt_jscc.model import Encoder
    big, x, at = nas.SuperEncoder().eval(), torch.rand(1, 3, 128, 128), (torch.tensor([64]), torch.tensor([7.]))
    torch.nn.init.normal_(big.robust.scale.weight, std=.01)
    d = {'width': 160, 'blocks': [('none', 2), ('swin', 1), ('swin', 1), ('none', 1), ('conv', 1), ('none', 2)]}
    assert nas.alone(d)['blocks'] == [['swin', 1, 4], ['swin', 1, 0], ['conv', 1, 0]]
    big.design, small_, c = d, Encoder(**nas.alone(d)).eval(), 160
    old = {'stage1.' + k.removeprefix('waves.'): v for k, v in big.state_dict().items() if k.startswith('waves.')}
    old |= {'stage3.0.weight': big.start.weight, 'stage3.0.bias': big.start.bias, 'head.0.weight': big.last.weight, 'head.0.bias': big.last.bias,
            'head.1.weight': big.head.weight, 'head.1.bias': big.head.bias} | {'robust.' + k: v for k, v in big.robust.state_dict().items()}
    for i, (place, kind) in enumerate(((1, 'swin'), (2, 'swin'), (4, 'conv'))):
        p = big.places[place]
        old |= {f'stage3.1.{i}.{k}': v for k, v in getattr(p, kind).state_dict().items()}
        if kind == 'swin':
            for part in ('weight', 'bias'):
                old[f'stage3.1.{i}.qkv.{part}'] = torch.cat([getattr(getattr(p, n), part)[:c][(slice(None), slice(c)) if part == 'weight' else slice(None)] for n in 'qkv'])
    want = small_.state_dict()
    cut = {k: old[k].detach()[tuple(slice(n) for n in v.shape)] for k, v in want.items()}
    half = big.robust.told[2]                       # its first half is `grow`, its second half is `move`
    for part in ('weight', 'bias'):
        a, b = getattr(half, part).detach().chunk(2)
        cut[f'robust.told.2.{part}'] = torch.cat([a[:c], b[:c]])
    small_.load_state_dict(cut)
    with torch.no_grad():
        assert torch.allclose(small_(x, *at), big(x, *at), atol=1e-4)


def test_nas_evolution_finds_a_known_best():
    want = {'width': 128, 'blocks': [('conv', 1)] * nas.PLACES}
    judge = lambda d: {'value': (d['width'] == want['width']) + sum(tuple(b) == ('conv', 1) for b in d['blocks'])}
    tried = nas.evolve(judge, generations=15)
    assert tried[0]['value'] >= nas.PLACES and len({nas.key(t['design']) for t in tried}) == len(tried)
    assert nas.count() == 27_305


def test_nas_from_training_to_the_winner(data, tmp_path):
    training.train('base', data, tmp_path / 'super', small('base', 'encoder={"super": true}'))
    nas.main(['--model', str(tmp_path / 'super/model.pt'), '--data', str(data), '--out', str(tmp_path / 'nas.json'), '--pictures', '1', '--generations', '1', '--size', '3'])
    result = json.loads((tmp_path / 'nas.json').read_text())
    assert {'today', 'best', 'front', 'tried'} == set(result) and result['best']['ms'] > 0


def test_the_first_32_values_are_sent_at_every_size():
    v = torch.randn(1, MOST, 8, 8)
    assert all(float(keep(torch.tensor([n]), v)[:, :32].min()) == 1 for n in LENGTHS.values()) and min(LENGTHS.values()) == 32


class FakeDino(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Conv2d(3, 16, 14, 14)

    def forward_intermediates(self, x, indices, intermediates_only):
        return [self.net(x)] * len(indices)


def test_meaning_loss():
    torch.manual_seed(0)
    meaning, x = training.Meaning('cpu', FakeDino()), torch.rand(2, 3, 256, 256)
    guess = torch.rand(2, 3, 256, 256, requires_grad=True)
    assert float(meaning(x, x)) < 1e-5 < float(meaning(guess, x))
    meaning(guess, x).backward()
    assert guess.grad.abs().sum() > 0 and all(p.grad is None for p in meaning.parameters())


def test_a_picture_can_be_encoded_in_strips():
    torch.manual_seed(0)
    e, x = Encoder(**NEW).eval(), torch.nn.functional.interpolate(torch.rand(1, 3, 48, 16), scale_factor=16, mode='bilinear')
    with torch.no_grad():
        whole_picture, middle = e(x, *at()), e(x[:, :, 128:640], *at())[:, :, 8:24]
    assert (whole_picture[:, :, 16:32] - middle).abs().max() < .1 * whole_picture.std()


def test_wavelet_loses_nothing():
    waves, x = Wavelet(), torch.rand(1, 3, 128, 128)
    torch.nn.init.ones_(waves.scale)
    assert torch.allclose(waves(x).square().sum(), x.square().sum(), rtol=1e-4)


def test_every_value_gets_equal_power():
    even, v = EvenPower(MOST), torch.randn(8, MOST, 16, 16) * torch.logspace(1, -3, MOST).view(-1, 1, 1) + 3
    out = even(v)
    assert torch.allclose(out.square().mean((0, 2, 3)), torch.ones(MOST), atol=.02)
    for _ in range(1000):
        even(v)
    assert torch.allclose(even.eval()(v), out, atol=.02)                 # the fixed numbers used in tests agree with training
    before = even.train().mean.clone()
    even.frozen = True
    even(v + 5)
    assert torch.equal(even.mean, before)
    even.frozen = False
    even(v * float('nan'))
    assert torch.equal(even.mean, before)


def test_channel_mod_starts_neutral_and_then_uses_snr_and_size():
    torch.manual_seed(0)
    e, x = Encoder(**NEW).eval(), torch.rand(1, 3, 128, 128)
    assert torch.equal(e(x, *at(32, 0)), e(x, *at(128, 15)))
    torch.nn.init.normal_(e.mod.net[2].weight, std=.1)
    a = e(x, *at(64, 10))
    assert not torch.allclose(a, e(x, *at(64, 1))) and not torch.allclose(a, e(x, *at(32, 10)))
    assert sum(p.numel() for p in e.mod.parameters()) < 20_000


def test_sending_is_the_same_as_the_shortcut_used_in_training():
    values, n = torch.randn(1, MOST, 8, 16), torch.tensor([LENGTHS[24]])
    sent = scale(values, keep(n, values))
    air = pack(sent, LENGTHS[24])
    assert len(air) == symbols(128, 256, 24) and abs(float(air.abs().square().mean()) - 1) < 1e-4
    assert torch.allclose(unpack(air, 128, 256, LENGTHS[24]), sent, atol=1e-6)


@pytest.mark.parametrize('snr', [0., 10.])
def test_noise_level(snr):
    v = torch.randn(1, 64, 64, 64)
    error = (channel(v, torch.tensor([snr])) - v).square().mean()
    assert abs(float(error) - 10 ** (-snr / 10)) < .02
    assert float((channel(v, torch.tensor([snr]), fading=True) - v).square().mean()) < 1


def test_values_that_are_not_sent_never_reach_the_receiver():
    v = torch.randn(1, MOST, 8, 8)
    other = v.clone()
    other[:, 28:] = 99
    mask, noise = keep(torch.tensor([28]), v), lambda: torch.Generator().manual_seed(1)
    a, b = (channel(scale(t, mask), torch.tensor([5.]), mask, generator=noise()) for t in (v, other))
    assert torch.equal(a, b) and float(a[:, 28:].abs().max()) == 0


def test_shifted_windows_do_not_join_opposite_edges():
    block, x = SwinBlock(16, 2, 4, 2).eval(), torch.randn(1, 16, 16, 16)
    changed = x.clone()
    changed[..., 0] = 5 * torch.randn(1, 16, 16)                # not a constant: layer norm would remove that
    moved = (block(changed) - block(x)).abs().sum((0, 1, 2))
    assert moved[1:4].min() > 1e-3 and moved[-4:].max() < 1e-4


def test_strength_zero_gives_the_faithful_picture():
    model, x = Salt().eval(), torch.rand(1, 3, 128, 128)
    torch.nn.init.normal_(model.generator.finish.weight)
    args = x, torch.tensor([60]), torch.tensor([10.])
    with torch.no_grad():
        out, off = model(*args, generator=torch.Generator().manual_seed(0)), model(*args, strength=0, generator=torch.Generator().manual_seed(0))
    assert torch.equal(off['final'], off['faithful']) and torch.equal(out['faithful'], off['faithful'])
    assert not torch.equal(out['final'], out['faithful'])


def test_half_precision_as_on_the_gpu():
    model, x = Salt(encoder=NEW).eval(), torch.rand(1, 3, 512, 512)
    torch.nn.init.normal_(model.generator.finish.weight, std=.01)
    results = []
    for half in (False, True):
        with torch.inference_mode(), torch.autocast('cpu', torch.float16, enabled=half):
            results.append(model(x, torch.tensor([128]), torch.tensor([10.]), generator=torch.Generator().manual_seed(0)))
    for k in results[0]:
        assert (results[0][k] - results[1][k]).abs().max() < .03, k


def test_prepared_pictures(data):
    index = json.loads((data / 'main/index.json').read_text())
    assert index['dropped_copies_of_test_pictures'] == ['DIV2K_train_HR/copy_of_kodak.png']
    assert index['dropped_too_small'] == ['DIV2K_train_HR/tiny.png'] and index['count'] == 7
    main = Pictures(data / 'main')
    assert len(main.pictures[0][1]) == 2 and main.tile(main.pictures[0][1][0]).shape == (512, 512, 3)
    assert np.array_equal(Pictures(data / 'kodak').tile(Pictures(data / 'kodak').pictures[0][1][0]), np.asarray(photo(0)))
    assert len(Pictures(data / 'validation')) == 2 and len(Pictures([data / 'main', data / 'flickr'])) == 7 + 4
    assert torch.equal(Crops(main, 128)[5], Crops(main, 128)[5]) and Crops(main, 128)[5].shape == (3, 128, 128)
    assert next(whole(Pictures(data / 'kodak')))[1].shape == (1, 3, 256, 384)


def test_unpacked_tiles_give_the_same_crops(data, tmp_path):
    for name in ('main', 'flickr'):
        unpack_tiles(data / name, tmp_path / name, 2)
    png, plain = (Crops(Pictures([d / 'main', d / 'flickr']), 128) for d in (data, tmp_path))
    assert all(f.endswith('.plain') for f in plain.pictures.files)
    assert all(torch.equal(png[i], plain[i]) for i in range(40))


def small(stage, *more):
    return training.options_for(stage, ['steps=4', 'batch=2', 'crop=128', 'workers=0', 'warm_up=1', 'check_every=4', 'check_pictures=1',
                                        'print_every=2', *more])


def test_all_stages_and_the_final_test(data, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'looks_distance', lambda net, device: lambda a, b: (a - b).square().mean((1, 2, 3), keepdim=True))
    real = training.Meaning
    monkeypatch.setattr(training, 'Meaning', lambda device: real(device, FakeDino()))
    training.train('base', data, tmp_path / 'first', small('base', 'encoder={"wavelet": true, "even": true}'))
    training.train('base', data, tmp_path / 'base', small('base', 'encoder={"wavelet": true, "even": true, "robust": true}'), tmp_path / 'first/model.pt')
    training.train('gan', data, tmp_path / 'gan', small('gan'), tmp_path / 'base/model.pt')
    training.train('joint', data, tmp_path / 'joint', small('joint', 'meaning=1'), tmp_path / 'base/model.pt', warm=tmp_path / 'gan/last.pt')
    base, gan, joint = (load(tmp_path / k / 'model.pt') for k in ('base', 'gan', 'joint'))
    first, after, together = (m.base.state_dict() for m in (base, gan, joint))
    assert all(torch.equal(v, after[k]) for k, v in first.items())                  # the gan stage leaves the Swin alone
    changed = {k for k, v in first.items() if not torch.equal(v, together[k])}
    assert any(k.startswith('encoder') for k in changed) and any(k.startswith('decoder') for k in changed)
    assert not any('even' in k for k in changed)
    rows = evaluate.test(joint, Pictures(data / 'kodak'), torch.device('cpu'), [10], 1)
    assert {r['ratio'] for r in rows} == {'1/48', '1/24', '1/16', '1/12'} and all('final_psnr' in r for r in rows)


def test_a_split_run_equals_one_long_run(data, tmp_path, monkeypatch):
    training.train('base', data, tmp_path / 'long', small('base'))
    training.train('base', data, tmp_path / 'part', small('base'), hours=0)             # stops at the first look at the clock
    assert torch.load(tmp_path / 'part/last.pt', weights_only=True)['step'] == 2
    training.train('base', data, tmp_path / 'rest', small('base'), resume=tmp_path / 'part/last.pt')
    a, b = (torch.load(tmp_path / k / 'model.pt', weights_only=True)['model'] for k in ('long', 'rest'))
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(SystemExit):
        training.train('base', data, tmp_path / 'other', small('base', 'lr=0.1'), resume=tmp_path / 'part/last.pt')


def test_search_keeps_the_control_and_the_rule(data, tmp_path, monkeypatch):
    heavy = {k: search.weight(d) for k, d in search.DESIGNS.items()}
    assert max(heavy.values()) == heavy['control']                                      # the search only looks for lighter ones
    monkeypatch.setenv('PYTHONPATH', str(ROOT / 'src/algorithms'))
    monkeypatch.setattr(search, 'DESIGNS', {'control': {}, 'other': {'widths': [16, 32, 64]}, 'conv': {'widths': [64], 'swin': False}})
    timing = search.milliseconds
    monkeypatch.setattr(search, 'milliseconds', lambda designs: timing(designs, 1, (128, 128)))
    small_run = ['batch=2', 'crop=128', 'workers=0', 'warm_up=1', 'check_every=1', 'check_pictures=1', 'print_every=1']
    best = search.main(['--data', str(data), '--out', str(tmp_path / 's'), '--rounds', '[[1, 3], [2, 2]]', '--set', *small_run])
    table = json.loads((tmp_path / 's/search.json').read_text())
    assert '2' in table['control'] and sum('2' in v for v in table.values()) == 2 and len(table) == 3
    value = {k: v['2'] - search.PRICE * v['ms'] for k, v in table.items() if '2' in v}
    assert best == max(value, key=value.get)
