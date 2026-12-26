"""Training pictures. prepare_data.py cuts them once into 512x512 PNG tiles, stored in a few big files.

index.json lists the pictures; every tile is (file number, start, size).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch


def file_is_plain(name):
    return name.endswith('.plain')


class Pictures:
    """Reads one or more prepared sets, for example main and flickr."""

    def __init__(self, folders):
        self.files, self.pictures, self._open = [], [], {}
        for folder in map(Path, [folders] if isinstance(folders, (str, Path)) else folders):
            index, first = json.loads((folder / 'index.json').read_text()), len(self.files)
            self.files += [str(folder / f) for f in index['files']]
            self.pictures += [(p['name'], [(first + f, start, size) for f, start, size in p['tiles']]) for p in index['pictures']]

    def __len__(self):
        return len(self.pictures)

    def tile(self, place):
        file, start, size = place
        key = os.getpid(), file                     # every loader process opens its own files
        if key not in self._open:
            self._open[key] = os.open(self.files[file], os.O_RDONLY)
        block = os.pread(self._open[key], size, start)
        if file_is_plain(self.files[file]):         # made by unpack.py: height, width, pixels
            h, w = np.frombuffer(block, '<u4', 2)
            return np.frombuffer(block, np.uint8, offset=8).reshape(h, w, 3)
        return np.asarray(Image.open(io.BytesIO(block)).convert('RGB'))


class Crops(torch.utils.data.Dataset):
    """Item i is always the same random crop, so a run split over several sessions equals one long run."""

    def __init__(self, pictures, crop=256, seed=0):
        self.pictures, self.crop, self.seed = pictures, crop, seed

    def __getitem__(self, i):
        r = random.Random(f'{self.seed}:{i}')
        tile = self.pictures.tile(r.choice(r.choice(self.pictures.pictures)[1]))    # every picture is equally likely
        y, x = (r.randint(0, n - self.crop) for n in tile.shape[:2])
        cut = tile[y:y + self.crop, x:x + self.crop]
        return torch.from_numpy((cut[:, ::-1] if r.random() < .5 else cut).copy()).permute(2, 0, 1)


def to_float(x, device):
    return x.to(device, non_blocking=True).float() / 255


def whole(pictures, count=None, multiple=128):
    """Whole test pictures, cut in the middle to a multiple of 128. Yields name and a 1 x 3 x H x W tensor."""
    for name, tiles in pictures.pictures[:count]:
        a = pictures.tile(tiles[0])
        h, w = (n // multiple * multiple for n in a.shape[:2])
        y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
        yield name, torch.from_numpy(a[y:y + h, x:x + w].copy()).permute(2, 0, 1)[None]
