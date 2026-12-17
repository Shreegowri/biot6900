"""Synthetic tests of section identity and local contrasts."""
import unittest

import numpy as np
import pandas as pd

from phase3 import spatial as s


def mock_section():
    rows = []
    for b in range(4):
        for label, value, n in [("Stroma", b+1, 3), ("Invasive cancer", 0, 3),
                                ("Invasive cancer + lymphocytes", 50, 4)]:
            for i in range(n):
                rows.append(dict(section_id="X", subtype="ER", overlap_sample_id="case",
                                 lab_group="shared", treatment_status="unknown",
                                 on_tissue_with_label=True, Classification=label,
                                 array_row=b*8+i, array_col=i,
                                 **{k: value for k in s.METRICS}))
    return pd.DataFrame(rows)


def raw_example():
    ids = pd.Index(["AA-1", "CC-1"], name="spot_barcode")
    raw = dict(metadata=pd.DataFrame(dict(patientid="s", subtype="ER", nCount_RNA=[5, 6],
                                          nFeature_RNA=[2, 3], Classification=["Stroma", "Invasive cancer"]),
                                     index=ids),
               positions=pd.DataFrame(dict(in_tissue=1, array_row=[0, 1], array_col=[0, 1],
                                           pxl_row_in_fullres=[20, 11], pxl_col_in_fullres=[14, 9]),
                                      index=ids[::-1]), barcodes=ids)
    frame = s.join_positions("s", raw["metadata"], raw["positions"])
    frame = frame.assign(matrix_column=[1, 2], matrix_features=[2, 3], matrix_counts=[5, 6], depth=[5, 6],
                         LRRC15_counts=0, FAP_counts=0, LRRC15=0, FAP=0)
    return raw, frame


class SpatialChecks(unittest.TestCase):
    def test_exact_comparisons_and_support(self):
        rows, _ = s.analyze_section(mock_section())
        main = [r for r in rows if r["grid"] == "primary" and r["metric"] == "nmf_score"]
        self.assertEqual(len(main), 2)
        self.assertEqual(main[0]["comparison"], "Invasive cancer + lymphocytes")
        self.assertTrue(main[0]["dominant"])
        self.assertAlmostEqual(main[0]["local_delta"], -47.5)
        self.assertAlmostEqual(main[1]["local_delta"], 2.5)
        self.assertEqual(main[1]["n_blocks"], 4)

    def test_insufficient_matches_are_unknown(self):
        result = s.summarize_blocks([1, 2, 3])
        self.assertFalse(result["estimable"])
        self.assertTrue(np.isnan(result["local_delta"]))
        self.assertTrue(np.isnan(s.summarize_blocks([])["loo_min"]))

    def test_influence_range(self):
        result = s.summarize_blocks([1, 2, 3, 1000])
        self.assertEqual((result["local_delta"], result["loo_min"], result["loo_max"]), (2.5, 2, 3))

    def test_off_mask_does_not_count(self):
        frame = mock_section()
        frame.loc[0, "on_tissue_with_label"] = False
        blocks = s.grid_blocks(frame, "Invasive cancer", 8, 0)
        self.assertEqual(len(blocks), 3)

    def test_no_cross_section_matching(self):
        frame = mock_section()
        frame.loc[0, "section_id"] = "Y"
        with self.assertRaisesRegex(ValueError, "crossed sections"):
            s.grid_blocks(frame, "Invasive cancer", 8, 0)

    def test_case_alias_and_unlinked_status(self):
        sections = pd.DataFrame([dict(section_id=k, overlap_sample_id=s.SHARED.get(k, ""),
                                      spatial_subtype="TNBC") for k in sorted(s.SECTIONS)])
        samples = pd.DataFrame(dict(sample_id=list(s.SHARED.values()), spatial_id=list(s.SHARED),
                                    treatment_status="synthetic"))
        context = s.metadata(sections, samples).set_index("section_id")
        self.assertEqual(context.loc["CID4290", "overlap_sample_id"], "CID4290A")
        self.assertTrue(context.loc[list(s.ADDITIONAL), "treatment_status"].eq("unknown").all())

    def test_position_order_is_irrelevant(self):
        raw, frame = raw_example()
        self.assertEqual(s.check_section("s", frame.iloc[::-1], raw)["matched_filtered"], 2)

    def test_coordinate_disagreement_rejected(self):
        raw, frame = raw_example()
        frame.loc[0, "pxl_row_in_fullres"] += 1
        with self.assertRaisesRegex(ValueError, "pxl_row"):
            s.check_section("s", frame, raw)

    def test_barcode_against_matrix_order(self):
        raw, frame = raw_example()
        frame["matrix_column"] = [2, 1]
        with self.assertRaisesRegex(ValueError, "Barcode"):
            s.check_section("s", frame, raw)

    def test_target_removed_from_depth(self):
        raw, frame = raw_example()
        frame.loc[0, "LRRC15_counts"] += 1
        with self.assertRaisesRegex(ValueError, "depth"):
            s.check_section("s", frame, raw)
