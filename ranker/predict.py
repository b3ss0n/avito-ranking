"""Run the frozen ensemble on the original test file and sample submission."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .context import (
    expanded,
    graph,
    info,
    kernel,
    lexical,
    norm_info,
    normalize,
    slate,
    smooth,
    word_score,
)
from .features import (
    apply_adjustment,
    build_features,
    neural_input,
    shape,
    stem,
    text_info,
    tokenize,
)
from .models import final, neural, neural2, neural3, trees

NET_WEIGHT = 0.4
REPEAT_COEF = -0.9029424615557008
VIEW_COEF = np.array(
    [
        0.5773728894302074,
        0.31326005607472834,
        0.1849093659473392,
        0.6449079855217897,
        0.27230613723231917,
    ]
)


def score_block(source, weights_dir, version="v3"):
    torch.set_num_threads(3)
    a, search, ids = build_features(source, False)
    tokenize.cache_clear()
    b = trees(weights_dir, a)
    c = apply_adjustment(a, b, VIEW_COEF, source)[0]
    print("Tree scores and viewed-item correction ready", flush=True)
    tokenize.cache_clear()
    text_info.cache_clear()
    stem.cache_clear()
    r, Z = neural_input(a, ids, source)
    net = neural(weights_dir, a, Z)
    score = (1 - NET_WEIGHT) * (
        c + REPEAT_COEF * r.same_q.values.astype(float)
    ) + NET_WEIGHT * net

    del b, c, net
    tokenize.cache_clear()
    shape.cache_clear()
    print("Base scores ready", flush=True)
    raw = pd.read_csv(source, usecols=["query", "title"]).fillna("")
    ctx = slate(a, r, raw["query"].values, raw.title.values)
    print("Title and price context ready", flush=True)
    K = kernel(a, raw)

    print("Neighbour scores ready", flush=True)
    words = word_score(
        raw,
        json.loads((weights_dir / "title_weights.json").read_text(encoding="utf-8")),
    )
    align = 0.16 * (0.4 * ctx[:, 4] + 0.3 * ctx[:, 1] + 0.3 * ctx[:, 0])
    graph_data = graph(a, raw, ctx, r)
    print("Graph features ready", flush=True)
    if version == "v4":
        sm = smooth(a, raw, ctx)
        info.cache_clear()
        lx = lexical(raw)
        norm_info.cache_clear()
        normalize.cache_clear()
    del raw
    info.cache_clear()
    features = np.column_stack(
        [ctx[:, [0, 1, 3, 4, 5, 7, 8, 12, 9, 10, 11, 13, 14, 21, 23, 24]], K]
    )
    weights = np.array(json.loads((weights_dir / "weights.json").read_text()))
    adjust = features @ weights
    del features
    gc.collect()
    inputs2 = expanded(a, r, Z.numpy(), ctx)

    del r
    gc.collect()
    score = 0.60 * (score + adjust) + 0.40 * neural2(weights_dir, a, inputs2)

    inputs3 = torch.cat(
        [inputs2, 2 * torch.from_numpy(K), torch.from_numpy(graph_data)], 1
    )
    del inputs2, graph_data
    gc.collect()
    score = 0.60 * (score + words + align) + 0.40 * neural3(weights_dir, a, inputs3)
    del inputs3
    gc.collect()
    if version == "v3":
        if not np.isfinite(score).all():
            raise ValueError("Non-finite V3 prediction")
        return search, ids, score
    inputs4 = torch.cat(
        [
            Z,
            torch.from_numpy(ctx),
            2 * torch.from_numpy(K),
            torch.from_numpy(sm),
            torch.from_numpy(lx),
        ],
        1,
    )
    del sm, lx, ctx, Z, K
    score = final(weights_dir, a, score, inputs4)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite V4 prediction")

    return search, ids, score


def score_by_day(source, weights_dir, version="v3"):
    """Keep whole days together for history features and restore the template order."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="avito-ranking-") as directory:
        root = Path(directory)
        positions = {}
        total = 0
        # Preserve text, original decimal strings, missing values and the order within a day.
        for chunk in pd.read_csv(
            source, dtype=str, keep_default_na=False, chunksize=50000
        ):
            total += len(chunk)
            for day, frame in chunk.groupby("day", sort=False):
                day = int(day)
                part = root / f"{day}.csv"
                frame.to_csv(part, index=False, mode="a", header=not part.exists())
                positions.setdefault(day, []).append(frame.index.to_numpy())
        if not total:
            raise ValueError("Empty input")
        del chunk, frame
        search, items = np.empty(total, "S24"), np.empty(total, "S24")
        scores = np.empty(total, dtype=float)
        for day in sorted(positions):
            rows = np.concatenate(positions[day])
            print(f"Day {day} ({len(rows)} rows)", flush=True)
            search[rows], items[rows], scores[rows] = score_block(
                root / f"{day}.csv", weights_dir, version
            )
            gc.collect()
        return search, items, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=Path(__file__).resolve().parents[1] / "weights"
    )
    parser.add_argument("--version", choices=("v3", "v4"), default="v3")
    args = parser.parse_args()
    template, out = args.template, args.out
    if out.exists():
        parser.error(f"Output already exists: {out}")
    if not template.is_file():
        parser.error(f"Missing template: {template}")
    out.parent.mkdir(parents=True, exist_ok=True)
    search, ids, score = score_by_day(args.source, args.weights, args.version)
    write_submission(template, out, search, ids, score)


def write_submission(template, out, search, ids, score):
    """Check all identifiers before creating the output, including under python -O."""
    header = ["search_id", "item_id", "score"]
    if (
        len(search) != len(ids)
        or len(search) != len(score)
        or not np.isfinite(score).all()
    ):
        raise ValueError("Wrong number of predictions or non-finite score")
    with template.open(encoding="utf-8-sig", newline="") as inp:
        reader = csv.reader(inp)
        if next(reader, None) != header:
            raise ValueError("Expected template columns search_id,item_id,score")
        for line, (s, i) in enumerate(zip(search, ids, strict=True), start=2):
            row = next(reader, None)
            if row is None or len(row) != 3 or row[:2] != [s.decode(), i.decode()]:
                raise ValueError(
                    f"Template and test keys differ at row {line}. Use the original row order."
                )
        if next(reader, None) is not None:
            raise ValueError("Extra rows in template")
    with out.open("x", encoding="utf8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        for s, i, p in zip(search, ids, score, strict=True):
            writer.writerow([s.decode(), i.decode(), p])
    print(len(score), "rows saved")


if __name__ == "__main__":
    main()
