"""Synthetic source permutations. These fixtures do not represent study data."""
import gzip
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.io import mmwrite
from scipy.sparse import csr_matrix

from phase2.wang import compare, stable_features, read_source


class WangTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"ENSG{i:011d}" for i in (1, 2, 3)]
        self.var = pd.DataFrame({"source_id": self.ids}, index=["A", "B", "C"])
        self.features = pd.DataFrame([
            [self.ids[0] + ".5", "A", "Gene Expression"],
            [self.ids[1], "B", "Gene Expression"],
            [self.ids[2], "C", "Gene Expression"],
            ["adt", "A", "Antibody Capture"]
        ])
        self.source = csr_matrix([[2, 4, 3, 100], [4, 8, 1, 105], [3, 1, 5, 103]])

    def test_axis_order_is_not_an_identifier(self):
        var = self.var.iloc[[1, 2, 0]]
        x = self.source[:, [1, 2, 0]]
        summary, hits = compare("GSM", x, var, self.source, self.features, top_n=3)
        self.assertEqual(summary["median_count_overlap"], 1.0)
        self.assertEqual(summary["shared_ids"], 3)
        self.assertTrue(all(h["same_id_exact"] for h in hits))

    def test_count_vector_shift_and_equal_totals(self):
        # A and C have equal total and different profiles. Only exact matches count.
        x = self.source[:, [2, 1, 0]]
        summary, hits = compare("GSM", x, self.var, self.source, self.features, top_n=3)
        self.assertEqual(summary["top_other_id"], 2)
        self.assertLess(summary["median_count_overlap"], 1)
        self.assertEqual({h["source_symbol"]: h["matched_symbol"] for h in hits},
                         {"A": "C", "B": "B", "C": "A"})

    def test_duplicate_versioned_id_is_ambiguous(self):
        self.features.loc[2, 0] = self.ids[0]
        self.assertEqual(stable_features(self.features).tolist(), [self.ids[1]])

    def test_source_reordered_by_gsm_barcode(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ["bc.gz", "feat.gz", "matrix.mtx.gz"]]
            with gzip.open(paths[0], "wt") as f:
                f.write("A\nB\nC\n")
            self.features.to_csv(paths[1], sep="\t", index=False, header=False)
            with gzip.open(paths[2], "wb") as f:
                mmwrite(f, self.source.T)
            group, _ = read_source(paths, pd.Series(["C", "A"]))
            np.testing.assert_array_equal(group.toarray(), self.source[[2, 0]].toarray())
            for keys in [["C", "C"], ["D", "A"]]:
                with self.assertRaises(ValueError):
                    read_source(paths, pd.Series(keys))
