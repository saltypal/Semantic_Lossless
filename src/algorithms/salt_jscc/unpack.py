"""Unpacks prepared PNG tiles once into plain pixels on a fast disk, so that training does not wait for pictures.

    python -m salt_jscc.unpack DATA/main /tmp/plain/main

The crops stay exactly the same; only reading them is faster. Needs about 0.8 MB per tile.
"""
from __future__ import annotations

import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import time

import numpy as np

from .data import Pictures


def one_file(job):
    source, number, places, target = job
    pictures, new, at = Pictures(source), [], 0
    with open(target, 'wb') as f:
        for start, size in places:
            a = pictures.tile((number, start, size))
            block = np.asarray(a.shape[:2], '<u4').tobytes() + a.tobytes()
            f.write(block)
            new.append((start, at, len(block)))
            at += len(block)
    return number, new


def unpack(source, target, workers=None):
    source, target, begun = Path(source), Path(target), time.monotonic()
    target.mkdir(parents=True)
    index = json.loads((source / 'index.json').read_text())
    places = sorted({tuple(t) for p in index['pictures'] for t in p['tiles']})
    parts = [[(s, n) for f, s, n in places if f == i] for i in range(len(index['files']))]
    names = [f'{i:03d}.plain' for i in range(len(parts))]
    with Pool(workers or os.cpu_count()) as pool:
        moved = {(i, old): (i, at, n) for i, new in pool.imap_unordered(
            one_file, [(str(source), i, p, str(target / names[i])) for i, p in enumerate(parts)]) for old, at, n in new}
    for p in index['pictures']:
        p['tiles'] = [moved[f, s] for f, s, _ in p['tiles']]
    (target / 'index.json').write_text(json.dumps({**index, 'files': names}))
    print(f'{len(places)} tiles unpacked in {time.monotonic() - begun:.0f} s: {target}', flush=True)


if __name__ == '__main__':
    unpack(sys.argv[1], sys.argv[2])
