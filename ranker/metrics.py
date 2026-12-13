"""Offline evaluation using linear action gains and lexical item IDs."""

import numpy as np


def ndcg_at_10(frame):
    """Return one value per search with at least one positive action."""
    if not frame.target.isin([0, 1, 3]).all() or not np.isfinite(frame.score).all():
        raise ValueError("Invalid targets or non-finite scores")
    if frame.duplicated(["search_id", "item_id"]).any():
        raise ValueError("Duplicate search-item pair")

    def dcg(column):
        ranked = frame.sort_values(
            ["search_id", column, "item_id"], ascending=[True, False, True]
        )
        pos = ranked.groupby("search_id", sort=False).cumcount() + 1
        gain = ranked.target.where(pos <= 10, 0) / np.log2(1 + pos)
        return gain.groupby(ranked.search_id, sort=False).sum()

    ideal = dcg("target")
    return (dcg("score") / ideal).loc[ideal.gt(0)]
