"""Synthetic tests for the barcode audit."""
import gzip
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from audit.barcodes import reconcile, source_lists, summarize

A, C = "A" * 16 + "-1", "C" * 16 + "-1"


def rows(*labels):
    return pd.DataFrame([
        (cell, batch, donor, batch + "::" + donor, True) for cell, batch, donor in labels
    ], columns=["atlas_id", "batch", "donor_id", "patient_id", "is_caf"])


def links(*groups):
    return pd.DataFrame([
        (batch, donor, "GSE1", gsm, "sample") for gsm, batch, donor in groups
    ], columns=["batch", "donor_id", "series", "gsm", "title"])


class TestBarcodeLinks(unittest.TestCase):
    def test_no_matching_across_studies_or_donors(self):
        cells = rows(("pal__" + A, "pal_2021", "a"), ("pal__" + A + "_2", "pal_2021", "b"),
                     ("wang__" + A, "wang_2024", "a"))
        samples = links(("GSM1", "pal_2021", "a"), ("GSM2", "pal_2021", "b"),
                        ("GSM3", "wang_2024", "a"))
        table, _ = reconcile(cells, samples, {"GSM1": {C}, "GSM2": {A}, "GSM3": {A}})
        self.assertEqual(table.status.tolist(), ["unmatched", "unique", "unique"])
        self.assertEqual(table.gsm.tolist(), ["", "GSM2", "GSM3"])

    def test_ambiguous_candidates_never_expand_or_resolve_by_suffix(self):
        cells = rows(("pal__" + A, "pal_2021", "p"), ("pal__" + A + "_1", "pal_2021", "p"),
                     ("pal__" + C + "_25", "pal_2021", "p"))
        samples = links(("GSM2", "pal_2021", "p"), ("GSM1", "pal_2021", "p"))
        table, source = reconcile(cells, samples, {"GSM1": {A}, "GSM2": {A, C}})
        self.assertEqual(table.gsm.tolist(), ["", "", "GSM2"])
        self.assertEqual(table.candidate_gsms.tolist(), ["GSM1|GSM2", "GSM1|GSM2", "GSM2"])
        self.assertEqual(table.barcode.tolist(), [A, A, C])
        self.assertEqual(summarize(table)["ambiguous_scoped_barcodes"], 1)
        self.assertEqual(source.unique_atlas_rows.sum(), 1)

    def test_prevent_reuse_of_one_source_barcode(self):
        cells = rows(("pal__" + A, "pal_2021", "p"), ("pal__" + A + "_1", "pal_2021", "p"))
        result, _ = reconcile(cells, links(("GSM1", "pal_2021", "p")), {"GSM1": {A}})
        self.assertTrue(result.status.eq("ambiguous").all())

    def test_reject_wrong_prefix_or_malformed_suffix(self):
        samples = links(("GSM1", "pal_2021", "p"))
        for key in ["wang__" + A, "pal__" + A + "_x", "pal__" + A[:-2]]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Malformed"):
                reconcile(rows((key, "pal_2021", "p")), samples, {"GSM1": {A}})

    def test_duplicate_source_barcode_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "GSM1_example_barcodes.tsv.gz"
            with gzip.open(file, "wt") as out:
                out.write(A + "\n" + A + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate barcode"):
                source_lists(file.parent, links(("GSM1", "pal_2021", "p")))
