"""Regression tests for portable Stepik validation and template order."""

import base64
import csv
import hashlib
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from ranker.predict import write_submission
from tools.verify import verify_indices


class TestFiles(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.template = Path(directory.name) / "sample_submission.csv"
        self.out = self.template.with_name("predictions.csv")
        self.search = [b"a", b"a"]
        self.items = [b"01", b"02"]
        self.scores = np.array([0.75, 0.25])

    def write(self, text):
        self.template.write_text(text, encoding="utf-8-sig")
        write_submission(self.template, self.out, self.search, self.items, self.scores)

    def test_bom_and_existing_output(self):
        sample = "search_id,item_id,score\na,01,0\na,02,0\n"
        self.write(sample)
        with self.out.open(encoding="utf-8", newline="") as stream:
            self.assertEqual(
                list(csv.reader(stream))[1:], [["a", "01", "0.75"], ["a", "02", "0.25"]]
            )
        with self.assertRaises(FileExistsError):
            self.write(sample)

    def test_bad_template_leaves_no_output(self):
        for text in (
            "bad header\na,01,0\na,02,0\n",
            "search_id,item_id,score\na,02,0\na,01,0\n",
            "search_id,item_id,score\na,01,0\n",
            "search_id,item_id,score\na,01,0\na,02,0\na,03,0\n",
        ):
            with self.subTest(template=text), self.assertRaises(ValueError):
                self.write(text)
            self.assertFalse(self.out.exists())

    def test_compression_does_not_change_ranking(self):
        raw = bytes([4, 1, 0, 3, 2]) * 100
        reference = dict(
            searches=100,
            packed_indices=len(raw),
            indices_sha256=hashlib.sha256(raw).hexdigest(),
        )
        for level in (1, 9):
            verify_indices(
                base64.b64encode(zlib.compress(raw, level)), reference, "fixture"
            )
        for payload in (
            zlib.compress(raw[::-1]),
            zlib.compress(raw)[:-1],
            zlib.compress(raw) + b"extra",
        ):
            with self.assertRaises(ValueError):
                verify_indices(base64.b64encode(payload), reference, "fixture")
