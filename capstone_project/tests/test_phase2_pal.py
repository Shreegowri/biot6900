"""Synthetic checks for the Pal GEO comparison, with no network calls."""
import unittest
import numpy as np
import pandas as pd

from phase2 import pal


def frame():
    return pd.DataFrame(dict(
        batch="pal_2021", series="GSE161529", gsm=["GSM1", "GSM2", ""], patient_id="P",
        atlas_id=["c1", "c2", "c3"], barcode="ACGT", status=["unique", "unique", "ambiguous"],
        n_candidates=[1, 1, 2], is_caf=[True, True, False]))


class TestPal(unittest.TestCase):
    def test_identical_barcodes_across_samples_and_ambiguous_exclusion(self):
        self.assertEqual(set(pal.choose(frame()).atlas_id), {"c1", "c2"})

    def test_duplicate_in_gsm_fails(self):
        cells = frame()
        cells.loc[1, "gsm"] = "GSM1"
        with self.assertRaises(ValueError):
            pal.choose(cells)

    def test_sampling_deterministic(self):
        cells = pd.concat([frame().iloc[:1]] * 120, ignore_index=True)
        cells.atlas_id = "cell" + cells.index.astype(str)
        cells.barcode = "tag" + cells.index.astype(str)
        first = pal.choose(cells)
        self.assertEqual(len(first), 64)
        self.assertTrue(first.equals(pal.choose(cells.iloc[::-1])))

    def test_row_order_and_symbol_changes(self):
        source = pd.DataFrame({"ensembl_id": ["e1", "e2", "e3"], "symbol": ["a", "b", "c"]})
        atlas = pd.DataFrame({"ensembl_id": ["e3", "e1", "e2"], "symbol": ["old", "a", "b"]})
        shared = pal.match_features(source, atlas)
        x = np.array([[3, 2, 1]])
        y = np.array([[100, 3, 2]])
        metrics, _, _ = pal.compare(x, y, shared)
        self.assertEqual(metrics["joint_differences"][0], 0)
        self.assertEqual(metrics["ensembl_differences"][0], 1)
        shifted = np.array([[1, 2, 3]])
        metrics, _, _ = pal.compare(x, shifted, shared)
        self.assertEqual(metrics["joint_differences"][0], 2)
        self.assertEqual(metrics["joint_umi_source"][0], metrics["joint_umi_atlas"][0])

    def test_duplicate_gene_key_fails(self):
        bad = pd.DataFrame({"ensembl_id": ["e1", "e1"], "symbol": ["a", "b"]})
        with self.assertRaises(ValueError):
            pal.match_features(bad, bad)

    def test_zeros_do_not_inflate_agreement(self):
        genes = pd.DataFrame({"ensembl_id": ["e1", "e2", "e3"], "symbol": ["a", "b", "c"]})
        metrics, _, _ = pal.compare(np.array([[1, 0, 0]]), np.array([[0, 1, 0]]),
                                    pal.match_features(genes, genes))
        self.assertEqual(metrics["joint_nonzero_union"][0], 2)
        self.assertEqual(metrics["joint_differences"][0], 2)
