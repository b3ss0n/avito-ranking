"""Small public fixture. All values are synthetic."""

import base64
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ranker.features import RAW, scaled
from ranker.metrics import ndcg_at_10
from ranker.predict import score_by_day
from tools.pack_submission import align_predictions, pack_submission


def sample(n_groups=12):
    rows = []
    for group in range(n_groups):
        for i in range(5):
            row = dict.fromkeys(RAW, 0)
            row.update(
                search_id=f"{group + 1:024x}",
                item_id=f"{100 + i:024x}",
                day=group % 2,
                query="велосипед 26",
                title=["Велосипед 26", "Шина 26", "Велосипед 24", "Колесо", ""][i],
                price=300 + 100 * i,
                category=27,
                location_id=3,
                user_history_present=1,
                user_known=1,
                user_item_views_7d=int(i == 1),
                user_views_7d=3,
                user_logcat_median_view_price_7d=500,
                price_vs_user_logcat_median_7d=np.log((3 + i) / 5),
                item_age_days=i + group / 100,
                pctr=(i + 1) / 15,
                target=(3 if group % 3 == 0 else 1) if i == group % 5 else 0,
            )
            rows.append(row)
    return pd.DataFrame(rows)


class TestRanking(unittest.TestCase):
    def test_linear_gain_and_tie(self):
        df = pd.DataFrame(
            dict(
                search_id=["x", "x", "y"],
                item_id=["b", "a", "c"],
                score=[1.0, 1.0, 0.0],
                target=[3, 1, 0],
            )
        )
        result = ndcg_at_10(df)
        self.assertEqual(list(result.index), ["x"])
        self.assertAlmostEqual(
            result.iloc[0], (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3))
        )

    def test_cutoff(self):
        df = pd.DataFrame(
            dict(
                search_id=["s"] * 11,
                item_id=list("abcdefghijk"),
                score=np.arange(11),
                target=[3] + [0] * 10,
            )
        )
        self.assertEqual(ndcg_at_10(df).iloc[0], 0)

    def test_constant_group(self):
        np.testing.assert_allclose(
            scaled(np.array([1.0, 1.0, 2.0, 4.0]), np.array([0, 0, 1, 1])),
            [0, 0, -1, 1],
        )

    def test_duplicate_and_invalid(self):
        keys = sample()[["search_id", "item_id"]]
        with self.assertRaises(ValueError):
            align_predictions(keys, keys.assign(score=np.nan))
        with self.assertRaises(ValueError):
            align_predictions(keys, pd.concat([keys, keys]).assign(score=1.0))

    def test_pack_tie(self):
        df = pd.DataFrame(
            dict(
                search_id=["x", "x", "x"],
                item_id=["b", "c", "a"],
                score=[1.0, 2.0, 1.0],
            )
        )
        output = pack_submission(df)
        self.assertEqual(
            zlib.decompress(base64.b64decode(output.splitlines()[2])), bytes([2, 0, 1])
        )

    def test_inference(self):
        df = sample().drop(columns="target")
        weights = Path(__file__).resolve().parents[1] / "weights"
        with tempfile.TemporaryDirectory() as path:
            src = Path(path) / "test.csv.gz"
            df.to_csv(src, index=False)
            for version in ("v3", "v4"):
                searches, items, scores = score_by_day(src, weights, version)
                np.testing.assert_array_equal(searches.astype(str), df.search_id)
                np.testing.assert_array_equal(items.astype(str), df.item_id)
                self.assertTrue(np.isfinite(scores).all())
                self.assertGreater(np.ptp(scores), 0)
