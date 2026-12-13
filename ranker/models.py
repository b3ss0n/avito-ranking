"""CatBoost and listwise networks. Checkpoints are averaged before standardization."""

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from torch import nn

from .features import scaled


class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.item = nn.Sequential(
            nn.Linear(n, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 24), nn.SiLU()
        )
        self.out = nn.Sequential(
            nn.Linear(48, 24), nn.SiLU(), nn.Dropout(0.1), nn.Linear(24, 1)
        )

    def forward(self, x, g, size):
        h = self.item(x)
        ctx = h.new_zeros((len(size), h.shape[1])).index_add_(0, g, h) / size[:, None]
        return self.out(torch.cat([h, ctx[g]], 1)).view(-1)


def batches(a, order, batch=192):
    """Yield complete searches with contiguous batch-local group indices."""
    starts = np.r_[0, np.flatnonzero(np.diff(a.group)) + 1, len(a)]
    sizes = np.diff(starts)
    for i in range(0, len(order), batch):
        ids = order[i : i + batch]
        s = sizes[ids]
        g = np.repeat(np.arange(len(s)), s)
        idx = starts[ids][g] + np.arange(len(g)) - np.repeat(np.cumsum(s) - s, s)
        yield (
            torch.from_numpy(idx).long(),
            torch.from_numpy(g).long(),
            torch.from_numpy(s).float(),
        )


def trees(weights_dir, a):
    pred = {}
    for k in ["action", "reg_full", "reg_without_pctr", "contact"]:
        model = CatBoostRegressor() if k.startswith("reg") else CatBoostClassifier()
        model.load_model(str(weights_dir / f"{k}.cbm"))
        X = a[model.feature_names_]
        pred[k] = (
            model.predict(X, thread_count=4)
            if k.startswith("reg")
            else model.predict_proba(X, thread_count=4)[:, 1]
        )
    g = a.group.values
    return (
        0.4 * scaled(pred["reg_full"], g)
        + 0.4 * scaled(pred["action"] + 2 * pred["contact"], g)
        + 0.2 * scaled(pred["reg_without_pctr"], g)
    )


def neural(weights_dir, a, Z):
    val = list(batches(a, np.arange(a.group.nunique()), 512))
    model = Net(Z.shape[1])
    model.eval()
    seeds = []
    with torch.no_grad():
        for seed in [11, 23, 37]:
            pred = []
            for ep in [4, 7, 9, 11]:
                model.load_state_dict(
                    torch.load(
                        weights_dir / f"net_{seed}_{ep}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                pred.append(torch.cat([model(Z[ix], g, s) for ix, g, s in val]).numpy())
            seeds.append(np.mean(pred, axis=0))
    return scaled(np.mean(seeds, axis=0), a.group.values)


def neural2(weights_dir, a, Z):
    val = list(batches(a, np.arange(a.group.nunique()), 512))
    model = Net(Z.shape[1])
    model.eval()
    seeds = []
    with torch.no_grad():
        for seed in [101, 137, 173]:
            pred = []
            for ep in [4, 7, 9, 11]:
                model.load_state_dict(
                    torch.load(
                        weights_dir / f"ctx_8_{seed}_{ep}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                pred.append(torch.cat([model(Z[ix], g, s) for ix, g, s in val]).numpy())
            seeds.append(np.mean(pred, axis=0))
    return scaled(np.mean(seeds, axis=0), a.group.values)


class LocalNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(n, 64), nn.SiLU(), nn.Dropout(0.18), nn.Linear(64, 24), nn.SiLU()
        )
        self.mix = nn.Sequential(
            nn.Linear(48, 24), nn.SiLU(), nn.Dropout(0.1), nn.Linear(24, 1)
        )

    def forward(self, x, g, size):
        h = self.inp(x)
        ctx = h.new_zeros((len(size), h.shape[1])).index_add_(0, g, h) / size[:, None]
        return self.mix(torch.cat([h - ctx[g], ctx[g]], 1)).view(-1)


def neural3(weights_dir, a, Z):
    val = list(batches(a, np.arange(a.group.nunique()), 512))
    model = LocalNet(Z.shape[1])
    model.eval()
    seeds = []
    with torch.no_grad():
        for seed in [33, 57, 79]:
            pred = []
            for ep in [4, 7, 9, 11]:
                model.load_state_dict(
                    torch.load(
                        weights_dir / f"local_8_{seed}_{ep}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                pred.append(torch.cat([model(Z[ix], g, s) for ix, g, s in val]).numpy())
            seeds.append(np.mean(pred, axis=0))
    return scaled(np.mean(seeds, axis=0), a.group.values)


class DualNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.item = nn.Sequential(
            nn.Linear(n, 56), nn.SiLU(), nn.Dropout(0.16), nn.Linear(56, 24), nn.SiLU()
        )
        self.mix = nn.Sequential(
            nn.Linear(48, 24), nn.SiLU(), nn.Dropout(0.12), nn.Linear(24, 2)
        )

    def forward(self, x, g, size):
        h = self.item(x)
        ctx = h.new_zeros((len(size), h.shape[1])).index_add_(0, g, h) / size[:, None]
        return self.mix(torch.cat([h, ctx[g]], 1))


def infer(weights_dir, d, seed, v, Z):
    model = DualNet(Z.shape[1])
    val = list(batches(v, np.arange(v.group.nunique()), 512))
    pred = []
    for epoch in [5, 8, 10]:
        model.load_state_dict(
            torch.load(
                weights_dir / f"dual_{d}_{seed}_{epoch}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        model.eval()
        with torch.no_grad():
            pred.append(torch.cat([model(Z[ix], g, s) for ix, g, s in val]).numpy())
    return np.mean(pred, axis=0)


def blend(s, z, h, w=0.4, add=0.0):
    return s * (1 - w) + z * w + h * add


def predicted(g, p):
    z = scaled(p[:, 0], g)
    h = np.log1p(2 / (1 + 6 * np.exp(-p[:, 1])))
    return z, h


def lexical4(X, g):
    g = pd.factorize(g, sort=False)[0]
    text = 0.5 * (X[:, 136] + X[:, 139]) - X[:, 144]
    normal = sum(scaled(X[:, j], g).clip(-3, 3) for j in [59, 60, 63]) / 3
    return 0.05 * text, 0.025 * normal


def combine4(s, z, h, X, g):
    f1, f2 = lexical4(X, g)
    return blend(s, z, h, 0.4, 1.5) + f1 + f2


def final(weights_dir, a, score, Z):
    p = np.mean([infer(weights_dir, 8, seed, a, Z) for seed in [12, 48, 90]], axis=0)
    return combine4(score, *predicted(a.group.values, p), Z.numpy(), a.group.values)
