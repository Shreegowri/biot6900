"""Synthetic specimens only. No outcome, spatial or clinical data are read."""
import itertools
import json
import unittest

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from phase3b.statistics import SCORES, analyze, sensitivity


def tissue(key="A", n=10, effect=0.6):
    # Equal depth/abundance distributions in both regions, with independent controls.
    j = np.tile(np.arange(n), 2)
    stroma = np.repeat([True, False], n)
    depth = (j + 2) * 17
    pan = (j % 4) / 10
    score = 1 + 0.13 * np.log1p(depth) + 0.4 * pan + effect * stroma
    frame = pd.DataFrame({"sample_id": key, "section_id": "slide_" + key,
                          "spot_id": [str(i) for i in range(len(j))],
                          "depth": depth, "stromal_fraction": np.where(stroma, 0.5, 0.1),
                          "tumor_fraction": np.where(stroma, 0.1, 0.5),
                          **{col: score.copy() for col in SCORES}})
    frame["pan_no_lum_score"] = pan
    return frame


class TestBordetStatistics(unittest.TestCase):
    def test_equal_specimen_weight_and_adjusted_effect(self):
        rows = pd.concat([tissue("A", n=10), tissue("B", n=150, effect=-0.3)], ignore_index=True)
        result, summary = analyze(rows.sample(frac=1, random_state=4))
        self.assertEqual(result.sample_id.tolist(), ["A", "B"])
        np.testing.assert_allclose(result.delta_nmf_score, [0.6, -0.3])
        np.testing.assert_allclose(result.adjusted_nmf, [0.6, -0.3])
        self.assertAlmostEqual(summary["metrics"]["nmf_score"]["median"], 0.15)
        self.assertEqual(summary["metrics"]["nmf_score"]["positive"], 1)
        self.assertEqual(summary["eligible"], 2)
        self.assertFalse(summary["verified_patient_key"])
        json.dumps(summary, allow_nan=False)

    def test_stroma_tumor_tie_and_mixture(self):
        data = tissue()
        extra = data.iloc[:2].copy()
        extra["spot_id"] = ["z1", "z2"]
        extra["tumor_fraction"] = [0.5, 0.3]
        extra["stromal_fraction"] = [0.5, 0.4]
        extra["nmf_score"] = 500
        row = analyze(pd.concat([data, extra]))[0].iloc[0]
        self.assertTrue(row.eligible)
        self.assertEqual((row.n_stroma, row.n_tumor, row.n_ties, row.n_mixed), (10, 10, 1, 1))
        self.assertAlmostEqual(row.delta_nmf_score, 0.6)

    def test_minimum_support_and_no_comparisons(self):
        rows, summary = analyze(tissue().iloc[1:])
        self.assertEqual(rows.reason.iat[0], "insufficient_stroma")
        self.assertTrue(np.isnan(rows.delta_nmf_score.iat[0]))
        self.assertIsNone(summary["metrics"]["nmf_score"]["median"])
        self.assertIsNone(summary["sensitivity"]["p_max"])
        json.dumps(summary, allow_nan=False)
        empty, out = analyze(pd.DataFrame(columns=tissue().columns))
        self.assertTrue(empty.empty)
        self.assertEqual(out["eligible"], 0)
        json.dumps(out, allow_nan=False)

    def test_rank_deficient_stays_in_unadjusted(self):
        d = tissue()
        d["depth"] = 50
        rows, summary = analyze(d)
        self.assertEqual(rows.adjusted_status.iat[0], "rank_deficient")
        self.assertTrue(np.isnan(rows.adjusted_nmf.iat[0]))
        self.assertEqual(summary["metrics"]["adjusted_nmf"]["n"], 0)
        self.assertEqual(summary["metrics"]["nmf_score"]["n"], 1)

    def test_key_failures(self):
        frame = tissue()
        with self.assertRaisesRegex(ValueError, "Repeated"):
            analyze(pd.concat([frame, frame.iloc[:1]]))
        frame.loc[0, "sample_id"] = "B"
        with self.assertRaisesRegex(ValueError, "multiple specimens"):
            analyze(frame)
        frame = tissue()
        frame.loc[0, "section_id"] = "other"
        with self.assertRaisesRegex(ValueError, "one directly annotated"):
            analyze(frame)
        frame = tissue()
        frame["sample_id"] = 1
        with self.assertRaisesRegex(ValueError, "sample_id"):
            analyze(frame)

    def test_nonfinite_or_incompatible_inputs(self):
        for col, value in (("depth", 0), ("FAP", np.inf), ("stromal_fraction", -0.1),
                           ("tumor_fraction", 0.7), ("marker_score", np.nan)):
            with self.subTest(col=col, value=value):
                frame = tissue()
                frame.loc[0, col] = value
                with self.assertRaises(ValueError):
                    analyze(frame)

    def test_all_subset_bound_matches_brute_force(self):
        values = np.array([1, -1, 2, 0, 3, 4, 2, 0])
        result = sensitivity(values)
        brute = []
        for n in (0, 1, 2):
            for removed in itertools.combinations(range(len(values)), n):
                left = np.delete(values, removed)
                test = binomtest(int((left > 0).sum()), int((left != 0).sum()))
                interval = test.proportion_ci(method="exact")
                brute.append((test.pvalue, interval.low, interval.high, test.statistic))
        self.assertEqual(len(brute), result["subset_count"])
        p, low, high, fraction = zip(*brute)
        self.assertAlmostEqual(max(p), result["p_max"])
        self.assertAlmostEqual(min(low), result["ci_low"])
        self.assertAlmostEqual(max(high), result["ci_high"])
        self.assertAlmostEqual(min(fraction), result["fraction_min"])
        self.assertAlmostEqual(max(fraction), result["fraction_max"])

    def test_null_when_all_nonzero_signs_can_be_removed(self):
        for vals in ([], [0, 0, 0], [0, 0, -1, 1]):
            result = sensitivity(vals)
            self.assertIsNone(result["p_max"])
            self.assertIsNone(result["ci_low"])
            json.dumps(result, allow_nan=False)

    def test_impossible_person_count_flagged(self):
        result = sensitivity([1] * 94)
        self.assertEqual(result["minimum_excess_for_size"], 2)
        self.assertEqual([r["count_compatible"] for r in result["scenarios"]], [False, False, True])
        self.assertEqual(result["subset_count"], 1 + 94 + (94 * 93 // 2))
        self.assertAlmostEqual(result["p_max"], 2 ** -91)
        with self.assertRaises(ValueError):
            sensitivity([1] * 95)
