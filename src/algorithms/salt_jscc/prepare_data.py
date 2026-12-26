"""Prepares the training pictures once, on a CPU machine with internet (a Kaggle notebook without GPU).

    python -m salt_jscc.prepare_data main   --out OUT --flickr FOLDER     # 2,663 training pictures, validation and test sets
    python -m salt_jscc.prepare_data flickr --out OUT --flickr FOLDER     # Flickr2K, only needed later for the GAN

Main set: DIV2K and CLIC, the same pictures as SwinJSCC and DecompJSCC, from the public archive of DecompJSCC
(https://huggingface.co/datasets/liuyh0308/DecompJSCC-datasets).
Validation: 100 Flickr2K pictures that are never trained on. Test: Kodak and CLIC2021 test.
A training picture that also appears in validation or test is dropped and listed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageOps

SITE = 'https://huggingface.co/datasets/liuyh0308/DecompJSCC-datasets/resolve/main/datasets/swinjscc_hr/'
TRAIN = ['DIV2K_train_HR', 'DIV2K_valid_HR', 'mobile_train_2020', 'mobile_valid_2020', 'professional_train_2020',
         'professional_valid_2020', 'clic2022_image_valid']
EXPECTED = 2663
TILE, SMALLEST, SHARD = 512, 256, 500 * 2 ** 20
SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp')


def listing():
    """The archive's own file list with SHA-256 values."""
    url = 'https://huggingface.co/api/datasets/liuyh0308/DecompJSCC-datasets/tree/main/datasets/swinjscc_hr?recursive=1'
    with urllib.request.urlopen(url, timeout=60) as r:
        return {f['path'].split('swinjscc_hr/')[1]: f.get('lfs', {}).get('oid') for f in json.load(r) if f['type'] == 'file'}


def download(name, folder, sha):
    out = Path(folder) / Path(name).name
    for attempt in range(4):
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(SITE + name, timeout=60) as r, out.open('wb') as f:
                while block := r.read(2 ** 22):
                    digest.update(block), f.write(block)
            if sha and digest.hexdigest() != sha:
                raise OSError(f'{name}: wrong SHA-256')
            return out
        except OSError as problem:
            print('download problem, trying again:', problem, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'Could not download {name}')


def fingerprint(image):
    """A tiny grey copy. Two pictures with nearly the same tiny copy are the same photo."""
    a = np.asarray(image.convert('L').resize((16, 16), Image.BOX), float).ravel()
    a = a - a.mean()
    return a / max(np.linalg.norm(a), 1e-6)


def starts(side):
    size = min(TILE, side)
    return size, sorted({int(v) for v in np.linspace(0, side - size, max(1, round(side / TILE)))})


def png(image):
    b = io.BytesIO()
    image.save(b, 'PNG', compress_level=3)
    return b.getvalue()


def cut(job):
    """Runs in a helper process: opens one picture and returns its name, tiny copy and tiles."""
    source, name, whole = job
    if name is None:
        data, name = Path(source).read_bytes(), Path(source).name
    else:
        with zipfile.ZipFile(source) as z:
            data = z.read(name)
        name = f'{Path(source).stem}/{Path(name).name}'
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    if whole == 'all':
        return name, fingerprint(image), [png(image)]
    if min(image.size) < SMALLEST:
        return name, None, []
    (h, tops), (w, lefts) = starts(image.height), starts(image.width)
    if whole == 'middle':
        tops, lefts = [(image.height - h) // 2], [(image.width - w) // 2]
    return name, fingerprint(image), [png(image.crop((x, y, x + w, y + h))) for y in tops for x in lefts]


def in_zip(path):
    with zipfile.ZipFile(path) as z:
        return [(str(path), n, 'tiles') for n in sorted(z.namelist()) if n.lower().endswith(SUFFIXES) and '__MACOSX' not in n]


class Writer:
    def __init__(self, folder):
        self.folder, self.files, self.pictures, self.handle = Path(folder), [], [], None
        self.folder.mkdir(parents=True, exist_ok=True)

    def add(self, name, tiles):
        places = []
        for t in tiles:
            if self.handle is None or self.handle.tell() > SHARD:
                self.files.append(f'tiles_{len(self.files):02d}.bin')
                self.handle = (self.folder / self.files[-1]).open('wb')
            places.append((len(self.files) - 1, self.handle.tell(), len(t)))
            self.handle.write(t)
        self.pictures.append({'name': name, 'tiles': places})

    def close(self, **notes):
        self.handle.close()
        size = sum((self.folder / f).stat().st_size for f in self.files) / 2 ** 30
        notes = {**notes, 'count': len(self.pictures), 'tiles': sum(len(p['tiles']) for p in self.pictures), 'gigabytes': round(size, 2)}
        (self.folder / 'index.json').write_text(json.dumps({**notes, 'files': self.files, 'pictures': self.pictures}))
        print(self.folder.name, json.dumps(notes), flush=True)


def write(jobs, folder, pool, known=None, **notes):
    """Cuts all pictures and leaves out copies of `known` ones. Returns the tiny copies."""
    out, prints, dropped, small = Writer(folder), [], [], []
    for i, (name, tiny, tiles) in enumerate(pool.map(cut, jobs, chunksize=2)):
        if not tiles:
            small.append(name)
        elif known is not None and len(known) and (known @ tiny).max() > .985:
            dropped.append(name)
        else:
            out.add(name, tiles), prints.append(tiny)
        if (i + 1) % 200 == 0:
            print(f'{Path(folder).name}: {i + 1} of {len(jobs)}', flush=True)
    out.close(**notes, dropped_copies_of_test_pictures=dropped, dropped_too_small=small)
    return np.array(prints)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('set', choices=('main', 'flickr'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--flickr', type=Path, required=True, help='folder that holds the Flickr2K pictures')
    p.add_argument('--scratch', type=Path, default=Path('/tmp/salt_download'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--local', type=Path, help='take the archives from this folder instead of the internet (for tests)')
    p.add_argument('--validation', type=int, default=100)
    o = p.parse_args()
    o.scratch.mkdir(parents=True, exist_ok=True)
    flickr = sorted(f for f in o.flickr.rglob('*') if f.suffix.lower() in SUFFIXES and 'LR' not in f.parent.name)
    if len(flickr) <= o.validation:
        raise SystemExit(f'Only {len(flickr)} Flickr2K pictures found in {o.flickr}')
    held = set(random.Random('salt validation').sample(flickr, o.validation))
    names = listing() if o.local is None else {f.relative_to(o.local).as_posix(): None for f in o.local.rglob('*') if f.is_file()}
    fetch = (lambda n: download(n, o.scratch, names[n])) if o.local is None else (lambda n: o.local / n)
    with ProcessPoolExecutor(o.workers) as pool:
        kodak = [(str(fetch(n)), None, 'all') for n in sorted(names) if n.startswith('Kodak/')]
        clic = [(a, b, 'all') for a, b, _ in in_zip(fetch('archives/clic2021_image_test.zip'))]
        target = o.out if o.set == 'main' else o.scratch / 'known'
        known = [write(kodak, target / 'kodak', pool), write(clic, target / 'clic2021', pool),
                 write([(str(f), None, 'middle') for f in sorted(held)], target / 'validation', pool)]
        if o.set == 'main':
            jobs, paths = [], [fetch(f'archives/{a}.zip') for a in TRAIN]
            for path in paths:
                jobs += in_zip(path)
            if o.local is None and not EXPECTED <= len(jobs) <= EXPECTED + 5:
                raise SystemExit(f'{len(jobs)} training pictures found, about {EXPECTED} expected')
            write(jobs, o.out / 'main', pool, np.concatenate(known), source=SITE)
        else:
            write([(str(f), None, 'tiles') for f in flickr if f not in held], o.out / 'flickr', pool, np.concatenate(known), source='Flickr2K')


if __name__ == '__main__':
    main()
