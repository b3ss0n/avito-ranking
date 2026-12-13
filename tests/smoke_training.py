"""Exercise a complete fit and prediction on synthetic searches, without competition data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ranker.predict import score_by_day
from ranker.refit import refit
from tests.test_ranker import sample


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        train, test, weights = (
            folder / "train.csv.gz",
            folder / "test.csv.gz",
            folder / "weights",
        )
        data = pd.concat(
            [
                sample(36).assign(
                    day=d,
                    search_id=lambda a: a.search_id.map(
                        lambda key: f"{int(key, 16) + 100 * d:024x}"
                    ),
                )
                for d in range(5)
            ],
            ignore_index=True,
        )
        data.to_csv(train, index=False)
        data.drop(columns="target").to_csv(test, index=False)
        refit(train, weights, "v4", recalibrate=True)
        assert len(list(weights.glob("*.pt"))) == 45
        assert len(list(weights.glob("*.cbm"))) == 4
        assert len(json.loads((weights / "weights.json").read_text())) == 32
        assert json.loads((weights / "title_weights.json").read_text(encoding="utf-8"))
        for version in ("v3", "v4"):
            searches, items, scores = score_by_day(test, weights, version)
            np.testing.assert_array_equal(searches.astype(str), data.search_id)
            np.testing.assert_array_equal(items.astype(str), data.item_id)
            assert np.isfinite(scores).all()
        print("End-to-end refit and prediction passed")


if __name__ == "__main__":
    main()
