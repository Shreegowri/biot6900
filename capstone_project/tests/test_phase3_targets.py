"""Synthetic unit controls for expression contrasts, not biological findings."""
import unittest

import numpy as np
import pandas as pd

from phase3.targets import (CAF_TYPES, SCORES, cohort, contrast, donor_tables, overlap_weights,
                            priority, summarize, summaries)


def toy(donor="patient-1"):
    counts = np.r_[np.ones(10), np.zeros(10), np.zeros(20)]
    depth = np.full(40, 1000)
    return pd.DataFrame({
        "sample_id": donor, "subtype": "ER+", "is_caf": [True]*20 + [False]*20,
        "celltype_major": ["CAFs"]*20 + ["PVL"]*20,
        "celltype_minor": [CAF_TYPES[0]]*10 + [CAF_TYPES[1]]*10 + ["PVL"]*20,
        "depth": depth, "matrix_features": 500, "LRRC15_counts": counts,
        "FAP_counts": 0, "FAP": 0., "LRRC15": np.log1p(10000 * counts / depth),
        "nmf_score": counts, "marker_score": 0.5,
    })


class TargetTests(unittest.TestCase):
    def test_standardization_removes_depth_only_signal(self):
        left, right = toy().iloc[:20].copy(), toy().iloc[:20].copy()
        left["depth"] = [1000]*5 + [3000]*15
        right["depth"] = [1000]*15 + [3000]*5
        for d in (left, right):
            d["LRRC15_counts"] = d.depth.eq(3000).astype(int)
            d["LRRC15"] = np.log1p(10000 * d.LRRC15_counts / d.depth)
        row = contrast(left, right, "LRRC15", True)
        self.assertEqual(row["overlap"], 10)
        self.assertAlmostEqual(row["detection_delta"], .5)
        self.assertAlmostEqual(row["adjusted_detection_delta"], 0.)
        self.assertAlmostEqual(row["adjusted_log2_depth_delta"], 0.)

    def test_no_support_means_missing(self):
        a, b = toy().copy(), toy().copy()
        a["depth"] = 2000
        row = contrast(a, b, "FAP", True)
        self.assertFalse(row["adjusted_eligible"])
        self.assertTrue(np.isnan(row["adjusted_detection_delta"]))
        self.assertEqual(row["detection_delta"], 0.)
        with self.assertRaises(ValueError):
            overlap_weights([111, 0], [111])

    def test_preserves_ties_and_empty_comparators(self):
        coverage, groups, spec, state = donor_tables(toy())
        self.assertEqual(coverage.covered.tolist(), [True, False])
        self.assertEqual(coverage.caf_share_detected.iloc[0], 1.)
        self.assertTrue(np.isnan(coverage.caf_share_detected.iloc[1]))
        self.assertEqual(len(groups), 12 * 4)
        self.assertTrue(spec[spec.comparator == "PVL"].eligible.all())
        self.assertFalse(spec[spec.comparator == "Cancer Epithelial"].eligible.any())
        self.assertTrue(state[state.score == "marker_score"].detection_delta.isna().all())
        self.assertAlmostEqual(state[(state.score == "nmf_score") & (state.marker == "LRRC15")]
                         .adjusted_detection_delta.iloc[0], 1.)

    def test_bootstrap_has_one_vote_per_donor(self):
        vals = np.r_[-5., -1., 0., 0., 4., 7., np.nan]
        x = summarize(vals)
        self.assertEqual(x, summarize(vals))
        self.assertEqual((x["donors"], x["positive"], x["ties"], x["negative"]), (6, 2, 2, 2))
        self.assertTrue(np.isnan(summarize([1., 3.])["lower"]))
        _, _, spec, state = donor_tables(toy())
        with self.assertRaises(ValueError):
            summaries(pd.concat([spec, spec]), state)

    def test_direction_gate_is_not_coverage_alone(self):
        genes = ["non_CAF", "PVL", "Cancer Epithelial", *SCORES]
        rows = pd.DataFrame({
            "min_caf": 20, "marker": "LRRC15", "comparison": genes,
            "metric": ["adjusted_detection_delta", "detection_delta", "detection_delta",
                       "adjusted_detection_delta", "adjusted_detection_delta"],
            "donors": 12, "positive": [8, 7, 7, 8, 7],
        })
        base = pd.DataFrame({"sample_id": list("abcdefghijkl"), "marker": "LRRC15",
                             "n_caf": 20, "covered": [True]*6 + [False]*6,
                             "detection": .2, "caf_share_detected": .7, "caf_fraction": .2})
        result = priority(base, rows, "LRRC15")
        self.assertTrue(result["broad_caf"])
        self.assertFalse(result["remodeling_associated"])
        rows.loc[4, "positive"] = 8
        self.assertTrue(priority(base, rows, "LRRC15")["remodeling_associated"])

    def test_duplicate_cell_id_fails_closed(self):
        d = toy()
        d["cell_id"] = "duplicate"
        with self.assertRaises(ValueError):
            cohort(d, pd.DataFrame({"sample_id": ["patient-1"]}))
