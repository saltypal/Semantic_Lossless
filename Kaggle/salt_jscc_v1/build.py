"""Writes the three Kaggle notebooks, pinned to one GitHub commit.

    python Kaggle/salt_jscc_v1/build.py                 # pins the current commit; it must already be on GitHub to run
"""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = 'https://github.com/saltypal/Semantic_Lossless.git'

GET_CODE = '''# Fetches only the SALT-JSCC code, at one fixed commit. Do not edit.
import os, subprocess, sys
COMMIT, REPO = '{commit}', '{repo}'
env = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1', GIT_TERMINAL_PROMPT='0')
try:                                                # only needed if the repository is private
    import base64
    from kaggle_secrets import UserSecretsClient
    key = base64.b64encode(('x-access-token:' + UserSecretsClient().get_secret('GITHUB_TOKEN')).encode()).decode()
    env.update(GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='http.https://github.com/.extraheader', GIT_CONFIG_VALUE_0='Authorization: Basic ' + key)
except Exception:
    pass
def git(*a): subprocess.run(['git', *a], check=True, env=env)
if not os.path.exists('/tmp/code'):
    git('clone', '-q', '--filter=blob:none', '--no-checkout', REPO, '/tmp/code')
    git('-C', '/tmp/code', 'sparse-checkout', 'set', 'src/algorithms/salt_jscc')
git('-C', '/tmp/code', 'checkout', '-q', COMMIT)
os.environ['PYTHONPATH'] = '/tmp/code/src/algorithms'
def run(*a):
    print('>', *a, flush=True)
    subprocess.run([str(x) for x in a], check=True)
print('Code ready at', COMMIT[:8])'''

PREPARE = [('markdown', '''# SALT-JSCC, step 1: prepare the pictures
Needs **no GPU**. Turn **Internet on** and add the dataset `daehoyang/flickr2k`.

1. Run once with `SET = 'main'`. This is all the base needs.
2. Later, for the GAN, run a second copy with `SET = 'flickr'`.

Choose **Save Version, Save & Run All**. Then attach this notebook's output to the training notebook.'''),
           ('code', "SET = 'main'            # 'main' or 'flickr'"), ('code', GET_CODE), ('code', '''from pathlib import Path
import shutil
print('free space, GB:', {p: shutil.disk_usage(p).free // 2 ** 30 for p in ('/kaggle/working', '/tmp')})
folders = [p for p in Path('/kaggle/input').rglob('*') if p.is_dir() and 'flickr2k' in str(p).lower() and next(p.glob('*.png'), None) and 'LR' not in p.name]
assert folders, 'Add the dataset daehoyang/flickr2k'
flickr = max(folders, key=lambda p: sum(1 for _ in p.glob('*.png')))
print('Flickr2K pictures:', flickr)
run(sys.executable, '-m', 'salt_jscc.prepare_data', SET, '--out', '/kaggle/working/salt_data', '--flickr', flickr, '--workers', os.cpu_count())''')]

TRAIN = [('markdown', '''# SALT-JSCC, step 2: training
Turn on **GPU T4 x2** and **Internet**. Attach the output of step 1. Set `RUN` below, then **Save Version, Save & Run All**.

| RUN | What it does | Also attach |
|---|---|---|
| `base` | Our Swin encoder and decoder, with the options in `ENCODER` | - |
| `search` | Hardware search: 8 light encoder designs, judged on quality and speed | - |
| `gan` | The GAN on a finished Swin, which stays fixed | output of `base`, and the `flickr` pictures |
| `joint` | The Swin and the GAN together | the same, and the output of `gan` |

**If a run stops at the time limit,** attach its output to the same notebook and run it again. It continues by itself.'''),
         ('code', '''RUN = 'base'
ENCODER = {'wavelet': True, 'even': True, 'robust': True}      # for 'base' only
CHANGES = []            # normally empty. Example: ['batch=8']
HOURS = 10.5            # stop and save after this time'''), ('code', GET_CODE), ('code', '''import json, torch
from pathlib import Path
assert RUN in ('base', 'search', 'gan', 'joint'), RUN
gpus = torch.cuda.device_count()
assert gpus, 'Turn on GPU T4 x2'
found = list(Path('/kaggle/input').rglob('index.json'))
data = Path('/tmp/data'); data.mkdir(exist_ok=True)
for f in found:                                     # the picture sets may sit in different inputs
    if f.parent.name in ('main', 'flickr', 'validation', 'kodak', 'clic2021') and not (data / f.parent.name).exists():
        (data / f.parent.name).symlink_to(f.parent)
print('Picture sets:', sorted(p.name for p in data.iterdir()), '| GPUs:', gpus)
assert (data / 'main').exists() and (data / 'validation').exists(), 'Attach the output of step 1'
plain = Path('/tmp/plain')                          # unpack the training pictures once: the GPUs then never wait for them
for name in ('main', *(['flickr'] if RUN in ('gan', 'joint') else [])):
    run(sys.executable, '-m', 'salt_jscc.unpack', data / name, plain / name)
    (data / name).unlink(), (data / name).symlink_to(plain / name)
def newest(run, name):
    files = [p for p in Path('/kaggle/input').rglob('*.pt') if (p.parent.name, p.name) == (run, name) or p.name == f'{run}_{name}']
    return max(files, key=lambda p: torch.load(p, map_location='cpu', weights_only=True)['step'], default=None)
out, resume = Path('/kaggle/working') / RUN, newest(RUN, 'last.pt')
start = newest('base' if RUN in ('gan', 'joint') else 'warm_base', 'model.pt') if RUN != 'search' else None     # warm_base: add RobustMod to a trained Swin
warm = newest('warm_gan', 'last.pt') or (newest('gan', 'last.pt') if RUN == 'joint' else None)      # an earlier GAN
assert start or RUN in ('base', 'search'), 'Attach the output of a base run'
settings = list(CHANGES)
if RUN == 'base':
    settings += ['encoder=' + json.dumps(ENCODER)]
print('Continue from:', resume, '| Start from:', start, '| Warm start:', warm, '| Settings:', settings)
run(sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'lpips==0.1.4')'''),
         ('code', '''# Gate 0: learn 10 pictures by heart first. If this fails, stop: a long run would be wasted.
if RUN == 'base' and resume is None and not ENCODER.get('super'):      # the NAS network changes its design at every step
    run(sys.executable, '-m', 'salt_jscc.learn_by_heart', '--data', data, '--encoder', json.dumps(ENCODER))'''),
         ('code', '''command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}', '-m', 'salt_jscc.train', RUN,
           '--data', data, '--out', out, '--hours', HOURS]
if resume: command += ['--resume', resume]
elif warm: command += ['--warm', warm]
if start: command += ['--start', start]
if RUN == 'search':
    command = [sys.executable, '-m', 'salt_jscc.search', '--data', data, '--out', out, '--hours', HOURS]
run(*command, *(['--set', *settings] if settings else []))'''),
         ('code', '''# Results. Kodak is used only for finished runs, never to choose between them.
if RUN != 'search':        # the search has printed its result above
    rows = [json.loads(line) for line in (out / 'log.jsonl').read_text().splitlines()]
    checks = [r for r in rows if 'validation' in r]
    if checks:
        v = checks[-1]['validation']
        print('step', checks[-1]['step'], json.dumps(v, indent=1))
        print('SCORE for comparing encoders (mean PSNR over the four ratios, 10 dB): %.3f dB' % (sum(v[f'faithful_1/{r}_10dB'] for r in (48, 24, 16, 12)) / 4))
    finished = torch.load(out / 'model.pt', map_location='cpu', weights_only=True)['finished']
    print('FINISHED' if finished else 'NOT FINISHED: attach this output to the same notebook and run it again')
    if RUN == 'base' and ENCODER.get('super'):
        run(sys.executable, '-m', 'salt_jscc.nas', '--model', out / 'model.pt', '--data', data, '--out', out / 'nas.json')
    elif finished and (data / 'kodak').exists():
        run(sys.executable, '-m', 'salt_jscc.evaluate', '--model', out / 'model.pt', '--data', data, '--set', 'kodak', '--out', out / 'test_kodak')''')]


TPU = [('markdown', '''# SALT-JSCC: the Swin stage on a TPU
Turn on **TPU v5e-8** and **Internet**, and attach the output of step 1.
A run that stops at the time limit continues by itself when its output is attached. To start a new schedule on trained
weights, attach that run too and put its folder name in `START`.
Kaggle gives TPUs only to accounts with a verified identity; without one it silently starts an ordinary machine.'''),
       ('code', '''RUNS = {'speed64': ['steps=400', 'batch=64', 'check_pictures=4'], 'speed128': ['steps=400', 'batch=128', 'check_pictures=4']}
ENCODER = {'light': {}, 'map': True, 'heavy': True}
START = ''              # folder name of an earlier run
REHEARSAL = False       # True: a few tiny steps on the processor, without a TPU
HOURS = 0.7             # limit for each run'''), ('code', GET_CODE), ('code', '''import glob, json
from pathlib import Path
tpu = bool(glob.glob('/dev/accel*') or glob.glob('/dev/vfio/[0-9]*'))
assert tpu or REHEARSAL, 'Kaggle gave no TPU. The account may need identity verification: Kaggle, Settings'
os.environ['PJRT_DEVICE'] = 'TPU' if tpu else 'CPU'
test = 'import torch, torch_xla; print(torch.__version__, torch_xla.__version__)'
if subprocess.run([sys.executable, '-c', test]).returncode:
    run(sys.executable, '-m', 'pip', 'install', '-q', 'torch==2.8.0', 'torch_xla[tpu]==2.8.0' if tpu else 'torch_xla==2.8.0')
    run(sys.executable, '-c', test)
print('TPU:', tpu, '| processors:', os.cpu_count())
data = Path('/tmp/data'); data.mkdir(exist_ok=True)
for f in Path('/kaggle/input').rglob('index.json'):
    if f.parent.name in ('main', 'validation', 'kodak') and not (data / f.parent.name).exists():
        (data / f.parent.name).symlink_to(f.parent)
assert (data / 'main').exists() and (data / 'validation').exists(), 'Attach the output of step 1\''''),
       ('code', '''for name, settings in RUNS.items():
    if not tpu:
        settings = ['steps=12', 'batch=2', 'crop=128', 'print_every=3', 'check_pictures=1']
    out = Path('/kaggle/working') / name
    old = [p for p in Path('/kaggle/input').rglob('last.pt') if p.parent.name == name]
    begin = [p for p in Path('/kaggle/input').rglob('model.pt') if START and p.parent.name == START]
    assert begin or not START, f'Attach the output of {START}'
    run(sys.executable, '-m', 'salt_jscc.train_tpu', '--data', data, '--out', out, '--hours', HOURS,
        *(['--resume', old[0]] if old else ['--start', begin[0]] if begin else []), '--set', *settings, 'encoder=' + json.dumps(ENCODER))
    run(sys.executable, '-c', f"from salt_jscc.system import load; load('{out}/model.pt'); print('model.pt opens in the normal code')")
    import torch
    if not name.startswith('speed') and torch.load(out / 'model.pt', map_location='cpu', weights_only=True)['finished'] and (data / 'kodak').exists():
        run(sys.executable, '-m', 'salt_jscc.evaluate', '--model', out / 'model.pt', '--data', data, '--set', 'kodak', '--seeds', '1', '--no-lpips', '--out', out / 'test_kodak')
    if not tpu:
        break''')]


def notebook(cells, commit, gpu, tpu=False):
    made = []
    for i, (kind, text) in enumerate(cells):
        if text is GET_CODE:
            text = text.replace('{commit}', commit).replace('{repo}', REPO)
        made.append({'cell_type': kind, 'id': f'cell{i}', 'metadata': {}, 'source': text.splitlines(keepends=True),
                     **({'execution_count': None, 'outputs': []} if kind == 'code' else {})})
    kaggle = {'accelerator': 'nvidiaTeslaT4' if gpu else 'tpuV5e8' if tpu else 'none', 'isInternetEnabled': True, 'isGpuEnabled': gpu, 'language': 'python', 'sourceType': 'notebook'}
    return {'cells': made, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'kaggle': kaggle},
            'nbformat': 4, 'nbformat_minor': 5}


def main():
    commit = sys.argv[1] if len(sys.argv) > 1 else subprocess.run(
        ['git', 'log', '-1', '--format=%H', '--', ':/src/algorithms/salt_jscc'], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()
    if len(commit) != 40:
        raise SystemExit('Commit src/algorithms/salt_jscc first')
    for name, cells, gpu in (('1_prepare_data', PREPARE, False), ('2_train', TRAIN, True), ('3_tpu', TPU, False)):
        (HERE / f'{name}.ipynb').write_text(json.dumps(notebook(cells, commit, gpu, name == '3_tpu'), indent=1) + '\n')
    print('Pinned to', commit)


if __name__ == '__main__':
    main()
