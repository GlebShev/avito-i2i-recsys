from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src import ranking


class RankingTest(unittest.TestCase):
    def test_denominator_includes_missing_contacts(self):
        rows = np.array([(1, 5, 0, 2), (1, 5, 1, 2)], dtype=[
            (k, "i4") for k in ("user", "anchor", "label", "total")])
        with TemporaryDirectory() as tmp, patch.object(ranking, "CACHE", Path(tmp)):
            (Path(tmp) / "1.txt").write_text("3 1 2")
            metrics = ranking.evaluate(rows, np.array([.8, .2]))
        expected = 1 / np.log2(3) / (1 + 1 / np.log2(3))
        self.assertAlmostEqual(metrics["ndcg"], expected)
        self.assertAlmostEqual(metrics["ndcg_all"], expected/3)
        self.assertEqual(metrics["recall"], .5)

    def test_future_changes_only_labels(self):
        with TemporaryDirectory() as tmp, patch.object(ranking, "CACHE", Path(tmp)):
            p = Path(tmp)
            subprocess.run(["c++", "-std=c++17", "src/engine.cpp", "-o", p/"engine"], check=True)
            np.array([[i, 1, 2, 3] for i in [11, 12, 13, 14]], "<i4").tofile(p/"catalog.bin")
            (p/"groups.txt").write_text("4 5")
            (p/"queries.bin").touch()

            def run(reply):
                # Buyer 7 already contacted 11 and then viewed 12 and 13.
                events = [(7, 0, -90000, 2), (7, 1, -87000, 0), (7, 2, -86800, 0),
                          (8, 3, -89000, 0), (7, reply, -86399, 2)]
                np.array([[u, i, 4*t+a] for u,i,t,a in events], "<i4").tofile(p/"history.bin")
                result = subprocess.check_output([p/"engine", p, "1", "100", "train"])
                return np.frombuffer(result, ranking.layout())

            a, b = run(1), run(3)
            self.assertEqual(set(a["item"]), {12, 14})
            self.assertEqual(a["item"][a["label"] == 1].tolist(), [12])
            self.assertEqual(b["item"][b["label"] == 1].tolist(), [14])
            np.testing.assert_array_equal(a["x"], b["x"])
