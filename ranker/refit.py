"""Refit CatBoost and listwise networks with frozen or re-estimated calibration."""

import argparse
import gc
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from torch.nn.functional import binary_cross_entropy_with_logits

from .context import expanded, graph, kernel, lexical, slate, smooth
from .features import RAW, build_features, neural_input, tokenize
from .models import DualNet, LocalNet, Net, batches

RELEASE = Path(__file__).resolve().parents[1] / "weights"
TREE_PARAMS = dict(
    iterations=240,
    learning_rate=0.1,
    depth=7,
    l2_leaf_reg=6,
    random_seed=71,
    thread_count=5,
    border_count=64,
    allow_writing_files=False,
    verbose=False,
)


RAW_ORDER = [
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def original_features(data):
    return RAW_ORDER + [
        name for name in data if name not in {*RAW, "day", "target", "group"}
    ]


def fit_trees(frame, out):
    # Keep the original training order of the columns, including for the pCTR ablation.
    for name in ("action", "reg_full", "reg_without_pctr", "contact"):
        filename = name + ".cbm"
        cls = CatBoostRegressor if name.startswith("reg") else CatBoostClassifier
        columns = original_features(frame)
        if name == "reg_without_pctr":
            columns = [f for f in columns if not f.startswith("pctr")]
        y = frame.target
        if name == "contact":
            y = y == 3
        elif name == "action":
            y = y > 0
        model = cls(**TREE_PARAMS)
        model.fit(frame[columns], y)
        model.save_model(str(out / filename))
        print("Saved", filename, flush=True)


def choice_loss(logits, target, groups, sizes):
    """Cross-entropy over candidates. Each search carries equal total weight."""
    dual = logits.ndim == 2
    relevance = (logits[:, 0] if dual else logits).clamp(-12, 12)
    total = sizes.new_zeros(len(sizes)).index_add_(0, groups, target)
    denominator = sizes.new_zeros(len(sizes)).index_add_(0, groups, relevance.exp())
    loss = (
        target / total[groups] * (denominator.log()[groups] - relevance)
    ).sum() / len(sizes)
    if dual:
        contact = binary_cross_entropy_with_logits(
            logits[:, 1],
            (target == 3).float(),
            reduction="none",
            pos_weight=target.new_tensor(6.0),
        )
        loss += 0.18 * (contact * (target > 0)).sum() / len(sizes)
    return loss


def fit_networks(frame, X, model_cls, seeds, prefix, out):
    dual = model_cls is DualNet
    checkpoints = (5, 8, 10) if dual else (4, 7, 9, 11)
    ids = np.arange(frame.group.nunique())
    y = torch.tensor(frame.target.values, dtype=torch.float)
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = model_cls(X.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.025)
        for epoch in range(max(checkpoints) + 1):
            if epoch == 8:
                optimizer.param_groups[0]["lr"] = 0.0015
            for ix, g, sizes in batches(
                frame, rng.permutation(ids), 256 if dual else 192
            ):
                optimizer.zero_grad(set_to_none=True)
                loss = choice_loss(model(X[ix], g, sizes), y[ix], g, sizes)
                loss.backward()
                optimizer.step()
            if epoch in checkpoints:
                torch.save(model.state_dict(), out / f"{prefix}_{seed}_{epoch}.pt")
        print("Saved", prefix, seed, flush=True)


def refit(source, out, version, recalibrate=False):
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=False)
    frame, search, items = build_features(source, True)
    del search
    if not frame.target.isin([0, 1, 3]).all():
        raise ValueError("Expected action weights 0, 1, 3")
    keep = (
        frame.target.gt(0).groupby(frame.group, sort=False).transform("any").to_numpy()
    )
    # History depends on all prior impressions, even those from searches without actions.
    tokenize.cache_clear()
    history, base = neural_input(frame, items, source)
    frame = frame.loc[keep].reset_index(drop=True)
    history = history.loc[keep].reset_index(drop=True)
    base = base[torch.from_numpy(keep.copy())]
    del items
    gc.collect()
    fit_trees(frame, out)
    fit_networks(frame, base, Net, (11, 23, 37), "net", out)
    raw = (
        pd.read_csv(source, usecols=["query", "title"])
        .loc[keep]
        .fillna("")
        .reset_index(drop=True)
    )
    ctx = slate(frame, history, raw["query"].values, raw.title.values)
    neighbors = 2 * torch.from_numpy(kernel(frame, raw))
    context = expanded(frame, history, base.numpy(), ctx)
    if recalibrate:
        from .calibration import estimate

        estimate(frame, base, history, raw, ctx, neighbors, context, out)
    fit_networks(frame, context, Net, (101, 137, 173), "ctx_8", out)
    local = torch.cat(
        [context, neighbors, torch.from_numpy(graph(frame, raw, ctx, history))], 1
    )
    del context, history
    fit_networks(frame, local, LocalNet, (33, 57, 79), "local_8", out)
    del local
    if version == "v4":
        dual = torch.cat(
            [
                base,
                torch.from_numpy(ctx),
                neighbors,
                torch.from_numpy(smooth(frame, raw, ctx)),
                torch.from_numpy(lexical(raw)),
            ],
            1,
        )
        fit_networks(frame, dual, DualNet, (12, 48, 90), "dual_8", out)
    if recalibrate:
        return
    for name in ("weights.json", "title_weights.json"):
        shutil.copyfile(RELEASE / name, out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--version", choices=("v3", "v4"), default="v3")
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Estimate new context and word weights on days 2 and 4",
    )
    args = parser.parse_args()
    refit(args.train, args.out, args.version, args.recalibrate)
