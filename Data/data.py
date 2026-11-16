# Load features and sensor sequences using the shared splits

"""Load UCI HAR as 561 features or raw 9x128 signals, split by subject."""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(DATA_DIR, "Raw", "UCI HAR Dataset")
SPLITS_FILE = os.path.join(DATA_DIR, "Splits", "subjects.json")

ACTIVITIES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]


def _load_official_split(split: str, kind: str, root: str):
    d = os.path.join(root, split)
    y = np.loadtxt(os.path.join(d, f"y_{split}.txt"), dtype=np.int64) - 1
    subjects = np.loadtxt(os.path.join(d, f"subject_{split}.txt"), dtype=np.int64)
    if kind == "features":
        X = np.loadtxt(os.path.join(d, f"X_{split}.txt"), dtype=np.float32)
    elif kind == "raw":
        sig = os.path.join(d, "Inertial Signals")
        X = np.stack([np.loadtxt(os.path.join(sig, f"{s}_{split}.txt"), dtype=np.float32)
                      for s in SIGNALS], axis=1)
    else:
        raise ValueError(f"kind must be 'features' or 'raw', got {kind!r}")
    return X, y, subjects


def load_all(kind: str, root: str = RAW_DIR):
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset not found at {root}. See Data/Raw/rawdatagoeshere.txt")
    cache = os.path.join(os.path.dirname(root), f"cache_{kind}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"], z["y"], z["subjects"]
    parts = [_load_official_split(s, kind, root) for s in ("train", "test")]
    X, y, subjects = (np.concatenate(a) for a in zip(*parts))
    np.savez(cache, X=X, y=y, subjects=subjects)
    return X, y, subjects


def load_splits(kind: str, splits_file: str = SPLITS_FILE, root: str = RAW_DIR):
    X, y, subjects = load_all(kind, root)
    with open(splits_file) as f:
        split_subjects = json.load(f)
    out = {name: (X[np.isin(subjects, split_subjects[name])], y[np.isin(subjects, split_subjects[name])])
           for name in ("train", "val", "test")}

    Xtr = out["train"][0]
    if kind == "features":
        mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
    else:
        mean = Xtr.mean(axis=(0, 2), keepdims=True)[0]
        std = Xtr.std(axis=(0, 2), keepdims=True)[0] + 1e-6
    return {k: (((Xs - mean) / std).astype(np.float32), ys) for k, (Xs, ys) in out.items()}


def make_loaders(splits: dict, batch_size: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ds = {k: TensorDataset(torch.from_numpy(X), torch.from_numpy(y)) for k, (X, y) in splits.items()}
    return (DataLoader(ds["train"], batch_size=batch_size, shuffle=True, generator=g),
            DataLoader(ds["val"], batch_size=1024),
            DataLoader(ds["test"], batch_size=1024))


if __name__ == "__main__":
    for kind in ("features", "raw"):
        s = load_splits(kind)
        print(kind, {k: v[0].shape for k, v in s.items()})
