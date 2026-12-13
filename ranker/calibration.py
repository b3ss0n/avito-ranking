"""Optional forward-only estimation of the two calibration tables from raw train data."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .context import terms
from .features import apply_adjustment
from .models import Net, neural, neural2, trees
from .predict import NET_WEIGHT, REPEAT_COEF, VIEW_COEF
from .refit import fit_networks, fit_trees


def shares(frame):
    groups = pd.factorize(frame.group, sort=False)[0]
    totals = np.bincount(groups, weights=frame.target)
    if np.any(totals <= 0):
        raise ValueError("Calibration requires searches with at least one action")
    return groups, frame.target.to_numpy() / totals[groups]


def fit_context(frame, base, features):
    groups, y = shares(frame)
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    matrix = np.ascontiguousarray(np.column_stack([base, features]), dtype=float)
    n = len(starts)

    def objective(w):
        s = matrix @ w
        z = s - np.maximum.reduceat(s, starts)[groups]
        p = np.exp(z)
        total = np.add.reduceat(p, starts)
        loss = (np.log(total).sum() - y @ z) / n
        grad = (matrix.T @ (p / total[groups] - y)) / n
        grad[1:] += 0.012 * w[1:]
        return loss + 0.006 * (w[1:] @ w[1:]), grad

    result = minimize(
        objective,
        np.r_[0.5, np.zeros(features.shape[1])],
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.05, None)] + [(None, None)] * features.shape[1],
        options={"ftol": 1e-10, "gtol": 1e-6},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[1:] / result.x[0]


def fit_words(frame, base, raw, vocabulary):
    groups, y = shares(frame)
    z = np.exp(0.5 * base)
    prob = z / np.bincount(groups, weights=z)[groups]
    obs, pred = Counter(), Counter()
    for tokens, actual, expected in zip(terms(raw), y, prob, strict=True):
        for token in set(tokens.split()) & vocabulary:
            obs[token] += actual
            pred[token] += expected
    return {t: (obs[t] - pred[t]) / (40 + pred[t]) for t in sorted(vocabulary)}


def estimate(frame, base, history, raw, ctx, neighbors, context, out):
    """Use day 2 for context calibration and day 4 for residual word weights."""
    if set(frame.day.unique()) != set(range(5)):
        raise ValueError("Expected the five original training days 0 through 4")
    counts = Counter()
    for row in terms(raw.loc[frame.day == 0]):
        counts.update(set(row.split()))
    vocabulary = {t for t, n in counts.items() if n >= 30}
    for day in (2, 4):
        train = (frame.day <= day - 2).to_numpy(copy=True)
        valid = (frame.day == day).to_numpy(copy=True)
        tr = frame.loc[train].reset_index(drop=True)
        v = frame.loc[valid].reset_index(drop=True)
        v["group"] = pd.factorize(v.group, sort=False)[0]
        text = raw.loc[valid].reset_index(drop=True)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fit_trees(tr, folder)
            fit_networks(tr, base[train], Net, (11, 23, 37), "net", folder)
            path = folder / "titles.csv"
            text.to_csv(path, index=False)
            tree = apply_adjustment(v, trees(folder, v), VIEW_COEF, path)[0]
            prev = history.loc[valid, "same_q"].to_numpy(dtype=float)
            score = (1 - NET_WEIGHT) * (
                tree + REPEAT_COEF * prev
            ) + NET_WEIGHT * neural(folder, v, base[valid])
            fields = [0, 1, 3, 4, 5, 7, 8, 12, 9, 10, 11, 13, 14, 21, 23, 24]
            features = np.column_stack(
                [ctx[valid][:, fields], neighbors.numpy()[valid] / 2]
            )
            if day == 2:
                weights = fit_context(v, score, features)
                (out / "weights.json").write_text(
                    json.dumps(weights.tolist(), indent=2)
                )
            else:
                fit_networks(tr, context[train], Net, (101, 137, 173), "ctx_8", folder)
                v2 = 0.6 * (score + features @ weights) + 0.4 * neural2(
                    folder, v, context[valid]
                )
                words = fit_words(v, v2, text, vocabulary)
                (out / "title_weights.json").write_text(
                    json.dumps(words, ensure_ascii=False), encoding="utf-8"
                )
