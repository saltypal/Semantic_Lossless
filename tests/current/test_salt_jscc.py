"""SALT-JSCC V1 on the CPU with random weights. These tests check the plumbing, not picture quality."""
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip('torch')

from src.algorithms.salt_jscc import evaluate, prepare_data, train as training
from src.algorithms.salt_jscc.data import Crops, Pictures, whole
from src.algorithms.salt_jscc.link import channel, keep, pack, scale, symbols, unpack
from src.algorithms.salt_jscc.model import HINT, LENGTHS, MOST, NO_HINT, Bands, Encoder, Generator, Hyperprior, SwinBlock, WideBlock, Wavelet, cost
from src.algorithms.salt_jscc.system import Base, Salt, load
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


def test_symbols_are_exact_with_and_without_hint():
    for ratio in LENGTHS:
        assert symbols(512, 768, ratio) * ratio == 512 * 768 * 3
        assert LENGTHS[ratio] + HINT == NO_HINT[ratio] <= MOST


def test_device_is_as_light_as_designed():
    x = torch.rand(1, 3, 512, 768)
    encoder, hyper = Encoder().eval(), Hyperprior().eval()
    features = encoder(x)[1]
    assert cost(encoder, x) + cost(hyper, x, features, torch.tensor([60.])) < 2.4


def test_encoder_options():
    x, plain = torch.rand(1, 3, 512, 768), cost(Encoder().eval(), torch.rand(1, 3, 512, 768))
    waves = Wavelet()
    torch.nn.init.ones_(waves.scale)
    assert torch.allclose(waves(x).square().sum(), x.square().sum(), rtol=1e-4)         # nothing is lost
    assert cost(Encoder(True, True).eval(), x) < 1.1 * plain                            # at most 10% heavier
    block, y = WideBlock(16, 2, 2).eval(), torch.randn(1, 16, 32, 32)
    near, far = y.clone(), y.clone()
    near[..., 8], far[..., 31] = 5 * torch.randn(1, 16, 32), 5 * torch.randn(1, 16, 32)     # not a constant: layer norm removes that
    seen = lambda t: float((block(t) - block(y))[..., :8].abs().max())
    assert seen(near) > 1e-4 and seen(far) == 0


def test_sending_is_the_same_as_the_shortcut_used_in_training():
    base, hint, n = torch.randn(1, MOST, 8, 16), torch.randn(1, HINT, 8, 16), torch.tensor([LENGTHS[24]])
    sent = scale(base, keep(n, base))
    air = pack(sent, hint, LENGTHS[24])
    assert len(air) == symbols(128, 256, 24)
    back, hint_back = unpack(air, 128, 256, LENGTHS[24])
    assert torch.allclose(back, sent, atol=1e-6) and torch.allclose(hint_back, hint, atol=1e-6)
    assert abs(float(air[:LENGTHS[24] * 64].abs().square().mean()) - 1) < 1e-4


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


def test_strength_matches_the_prototype():
    folder = ROOT / 'experiments/salt_jscc_v1_prototype'
    spec = importlib.util.spec_from_file_location('prototype_hint', folder / 'hint.py')
    hint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hint)
    a = np.random.default_rng(0).uniform(0, 255, (64, 96, 3))
    ours = Bands()(torch.from_numpy(a / 255).permute(2, 0, 1)[None].float())[0].flatten(1).T
    assert np.allclose(ours.numpy(), hint.strength(hint.to_freq(a)), atol=1e-3)


def test_strength_zero_gives_the_faithful_picture():
    model, x = Salt().eval(), torch.rand(1, 3, 128, 128)
    torch.nn.init.normal_(model.generator.finish.weight)
    args = x, torch.tensor([60]), torch.tensor([10.])
    with torch.no_grad():
        out, off = model(*args, generator=torch.Generator().manual_seed(0)), model(*args, strength=0, generator=torch.Generator().manual_seed(0))
    assert torch.equal(off['final'], off['faithful']) and torch.equal(out['faithful'], off['faithful'])
    assert not torch.equal(out['final'], out['faithful'])


def test_half_precision_as_on_the_gpu():
    model, x = Salt(encoder={'wavelet': True, 'wide': True}).eval(), torch.rand(1, 3, 512, 512)
    torch.nn.init.normal_(model.generator.finish.weight, std=.01)
    results = []
    for half in (False, True):
        with torch.inference_mode(), torch.autocast('cpu', torch.float16, enabled=half):
            results.append(model(x, torch.tensor([124]), torch.tensor([10.]), generator=torch.Generator().manual_seed(0)))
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


def test_all_three_stages_and_the_final_test(data, tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'looks_distance', lambda net, device: lambda a, b: (a - b).square().mean((1, 2, 3), keepdim=True))
    training.train('base', data, tmp_path / 'base', small('base', 'encoder={"wavelet": true, "wide": true}'))
    training.train('hyper', data, tmp_path / 'hyper', small('hyper'), tmp_path / 'base/model.pt')
    training.train('gan', data, tmp_path / 'gan', small('gan'), tmp_path / 'hyper/model.pt')
    training.train('gan', data, tmp_path / 'plain', small('gan', 'use_hint=false'), tmp_path / 'base/model.pt')
    # the GAN can also start before the hyperprior exists, and be continued on a newer base
    training.train('gan', data, tmp_path / 'early', small('gan'), tmp_path / 'base/model.pt')
    training.train('gan', data, tmp_path / 'late', small('gan', 'steps=2'), tmp_path / 'hyper/model.pt', warm=tmp_path / 'early/last.pt')
    assert load(tmp_path / 'late/model.pt').hyperprior is not None
    base, final, plain = (load(tmp_path / k / 'model.pt') for k in ('base', 'gan', 'plain'))
    for k, v in base.base.state_dict().items():                 # later stages must leave the base alone
        assert torch.equal(v, final.base.state_dict()[k]) and torch.equal(v, plain.base.state_dict()[k])
    assert plain.hyperprior is None
    rows = evaluate.test(final, Pictures(data / 'kodak'), torch.device('cpu'), [10], 1)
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
