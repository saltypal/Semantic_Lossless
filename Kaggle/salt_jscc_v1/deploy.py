"""Starts one of the notebooks on the Kaggle account that the command line is signed in to. Private, except
the picture sets with --public: one account prepares them once and all accounts read them.

    python Kaggle/salt_jscc_v1/deploy.py prepare                      # step 1, no GPU
    python Kaggle/salt_jscc_v1/deploy.py base --part even --encoder '{"wavelet": true, "even": true}'       # step 2, uses GPU hours
    python Kaggle/salt_jscc_v1/deploy.py gan --inputs USER/salt-base-even
    add --dry to only write the folder and show it
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
RUNS = ('base', 'search', 'gan', 'joint', 'tpu_base', 'tpu_test', 'tpu_rehearsal')      # tpu_test: speed only. The rehearsal needs no TPU


def build(run, user, encoder='{}', pictures=None, inputs=(), changes=(), hours=10.5, part='', files=(), start=''):
    """Returns the notebook with its settings filled in, and the Kaggle settings beside it."""
    first, tpu = run in ('prepare', 'prepare_flickr'), run.startswith('tpu')
    book = json.loads((HERE / ('1_prepare_data.ipynb' if first else '3_tpu.ipynb' if tpu else '2_train.ipynb')).read_text())
    cell = next(c for c in book['cells'] if c['cell_type'] == 'code')
    if first:
        cell['source'] = [f"SET = {'flickr' if run.endswith('flickr') else 'main'!r}"]
    elif tpu:
        new = {'START': f'START = {start!r}\n', 'REHEARSAL': f'REHEARSAL = {run == "tpu_rehearsal"}\n'}
        if encoder != '{}':
            new['ENCODER'] = f'ENCODER = {json.loads(encoder)!r}\n'
        if run == 'tpu_base':                       # the folder of the run is named after --part, so that later runs can find it
            new |= {'RUNS': f'RUNS = {({part or "base": list(changes)})!r}\n', 'HOURS': f'HOURS = {min(hours, 8.)}'}
        cell['source'] = [new.get(line.split(' ')[0], line) for line in cell['source']]
    else:
        cell['source'] = [f'RUN = {run!r}\n', f'ENCODER = {json.loads(encoder)!r}\n', f'CHANGES = {list(changes)!r}\n', f'HOURS = {hours}']
    name = 'salt-' + run.replace('_', '-') + (f'-{part}' if part else '')
    earlier = [] if first else [pictures or f'{user}/salt-prepare', *inputs]
    return book, {'id': f'{user}/{name}', 'title': name, 'code_file': 'notebook.ipynb', 'language': 'python', 'kernel_type': 'notebook',
                  'is_private': True, 'enable_gpu': not first and not tpu, 'enable_tpu': run in ('tpu_test', 'tpu_base'), 'enable_internet': True, 'dataset_sources': ['daehoyang/flickr2k'] if first else list(files),
                  'kernel_sources': earlier, 'competition_sources': [], 'model_sources': []}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', choices=('prepare', 'prepare_flickr', *RUNS)), p.add_argument('--user', required=True, help='expected Kaggle user name')
    p.add_argument('--encoder', default='{}'), p.add_argument('--pictures', help='notebook that prepared the pictures, USER/NAME')
    p.add_argument('--inputs', nargs='*', default=[], help='earlier runs to continue or start from, USER/NAME'), p.add_argument('--dry', action='store_true')
    p.add_argument('--changes', nargs='*', default=[], help='for example steps=100000')
    p.add_argument('--hours', type=float, default=10.5), p.add_argument('--part', default='', help='added to the notebook name'), p.add_argument('--files', nargs='*', default=[], help='private datasets with weights')
    p.add_argument('--start', default='', help='tpu_base: folder name of the earlier run to start from, attached with --inputs')
    p.add_argument('--public', action='store_true', help='only for prepare and prepare_flickr')
    a = p.parse_args()
    if a.public and not a.run.startswith('prepare'):
        p.error('Training runs and models stay private')
    book, settings = build(a.run, a.user, a.encoder, a.pictures, a.inputs, a.changes, a.hours, a.part, a.files, a.start)
    settings['is_private'] = not a.public
    folder = Path(tempfile.mkdtemp(prefix='salt_deploy_'))
    (folder / 'notebook.ipynb').write_text(json.dumps(book)), (folder / 'kernel-metadata.json').write_text(json.dumps(settings, indent=1))
    print(json.dumps(settings, indent=1))
    if a.dry:
        return print('Not started. Folder:', folder)
    found = subprocess.run(['kaggle', 'config', 'view'], capture_output=True, text=True).stdout
    signed_in = re.search(r'username: *(\S+)', found)
    if not signed_in or signed_in.group(1) != a.user:
        raise SystemExit(f'Signed in as {signed_in and signed_in.group(1)}, expected {a.user}. Nothing was started')
    subprocess.run(['kaggle', 'kernels', 'push', '-p', folder, *(['--accelerator', 'NvidiaTeslaT4'] if settings['enable_gpu'] else ['--accelerator', 'TpuV5E8'] if settings['enable_tpu'] else [])], check=True)


if __name__ == '__main__':
    main()
