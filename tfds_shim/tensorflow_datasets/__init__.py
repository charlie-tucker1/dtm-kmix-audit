"""Minimal tensorflow_datasets shim: just enough for thrmlDenoising's
load_dataset() to work without installing TensorFlow.

Supports tfds.load(name, batch_size=-1, data_dir=...) for 'mnist' and
'fashion_mnist', returning {'train': {'image': (N,28,28,1) uint8, 'label': (N,)},
'test': {...}} numpy dicts, and tfds.as_numpy() as identity.
"""

import gzip
import os
import struct
import urllib.request

import numpy as np

_MIRRORS = {
    "mnist": "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "fashion_mnist": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
}

_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _fetch(url: str, path: str):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[tfds-shim] downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def _read_idx_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad magic {magic} in {path}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows, cols, 1)


def _read_idx_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad magic {magic} in {path}"
        return np.frombuffer(f.read(), dtype=np.uint8)


def load(name: str, batch_size: int = -1, data_dir: str = "datasets/"):
    if name not in _MIRRORS:
        raise ValueError(f"tfds shim only supports {list(_MIRRORS)}, got {name!r}")
    assert batch_size == -1, "shim only supports batch_size=-1 (full dataset)"
    base = _MIRRORS[name]
    d = os.path.join(data_dir, name)
    out = {}
    for split, img_key, lbl_key in [
        ("train", "train_images", "train_labels"),
        ("test", "test_images", "test_labels"),
    ]:
        img_path = _fetch(base + _FILES[img_key], os.path.join(d, _FILES[img_key]))
        lbl_path = _fetch(base + _FILES[lbl_key], os.path.join(d, _FILES[lbl_key]))
        out[split] = {
            "image": _read_idx_images(img_path),
            "label": _read_idx_labels(lbl_path),
        }
    return out


def as_numpy(x):
    return x
