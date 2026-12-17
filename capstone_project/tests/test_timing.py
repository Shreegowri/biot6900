"""Synthetic examples for the study-level eligibility and overlap safeguards."""
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from audit.atlas import WU, patient_key
from audit.overlap import BASSEZ, QIAN, contrast, similarities, unique_barcodes
from audit.timing import KEY, NAIVE, PRIOR, UNKNOWN, classify


class TimingTest(unittest.TestCase):
    def setUp(self):
        records = [(BASSEZ, "BIOKEY_1", NAIVE, "unknown"),
                   (QIAN, "qian_49", NAIVE, "unknown"),
                   (QIAN, "qian_50", NAIVE, "unknown"),
                   ("tietscher_2023", "TBB011", NAIVE, "M1pul"),
                   ("wang_2024", "BC389_Tumor", UNKNOWN, "unknown"),
                   (WU, "CID1", NAIVE, "unknown"),
                   ("other", "d1", PRIOR, "M0")]
        self.annotation = pd.DataFrame(records, columns=KEY + ["timing", "m_stage"])
        self.specimens = self.annotation[KEY].copy()
        self.specimens["patient_id"] = [patient_key(a, b) for a, b, *_ in records]
        self.specimens["role"] = "candidate_discovery"
        self.flags = pd.DataFrame([(BASSEZ, "BIOKEY_1", QIAN, "qian_49")],
                                  columns=["batch_a", "donor_a", "batch_b", "donor_b"])

    def test_discovery_no_leakage(self):
        result = classify(self.specimens, self.annotation, self.flags)
        self.assertEqual(result.loc[result.conservative_discovery, "donor_id"].tolist(), ["BIOKEY_1"])
        self.assertEqual(set(result.loc[result.overlap_flag, "donor_id"]), {"BIOKEY_1", "qian_49"})
        self.assertEqual(result.loc[result.known_m1, "donor_id"].tolist(), ["TBB011"])

    def test_missing_evidence(self):
        with self.assertRaisesRegex(ValueError, "clinical labels"):
            classify(self.specimens, self.annotation.iloc[:-1], self.flags)

    def test_cross_join(self):
        with self.assertRaises(pd.errors.MergeError):
            classify(self.specimens, pd.concat([self.annotation, self.annotation]), self.flags)

    def test_reassigned_patient(self):
        self.specimens.loc[1, "patient_id"] = self.specimens.loc[0, "patient_id"]
        with self.assertRaisesRegex(ValueError, "patient key"):
            classify(self.specimens, self.annotation, self.flags)

    def test_scoped_tags(self):
        ids = ["study__" + i * 16 for i in "AACCAG"]
        self.assertEqual(unique_barcodes(ids, range(6)), {"G" * 16: 5})
        self.assertEqual(unique_barcodes(ids, [0, 2]), {"A" * 16: 0, "C" * 16: 2})
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            unique_barcodes(["missing"], [0])

    def test_weighted_overlap(self):
        genes, counts = similarities(csr_matrix([[2, 2, 0]]), csr_matrix([[2, 1, 3]]))
        self.assertAlmostEqual(genes, 2 / 3)
        self.assertAlmostEqual(counts, 3 / 7)

    def test_control_shift(self):
        class FakeMatrix(dict):
            attrs = {"shape": (4, 2)}
        m = FakeMatrix(indices=np.array([0, 1, 0, 1]), data=np.ones(4))
        result = contrast(m, np.arange(5), [(0, 2), (1, 3)])
        self.assertEqual(result["umi_jaccard"], 1)
        self.assertEqual(result["shifted_umi_jaccard"], 0)


if __name__ == "__main__":
    unittest.main()
