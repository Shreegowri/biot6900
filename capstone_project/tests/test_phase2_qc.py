"""Small synthetic controls. These values are not study observations."""
import tempfile
from pathlib import Path
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from phase2.qc import PANELS, MITO, FORBIDDEN, annotation, classify, extract, aggregate


def fake_cells(n=20):
    d = pd.DataFrame({
        "atlas_id": [f"id_{k}" for k in range(n)], "batch": "test",
        "donor_id": "X", "patient_id": "test::X", "gsm": "",
        "author_cell_type": "CAFs (DPT+)", "is_caf": True, "counts": 1000,
        "genes_detected": 500, "ambiguous_specimen": False,
        "mito_umi": 15, "mito_detected": 6, "mapped_fraction": 0.98,
    })
    for p in PANELS:
        d[p + "_umi"] = 0
        d[p + "_detected"] = 0
    return d


def activate(d, rows, panel):
    d.loc[rows, panel + "_umi"] = 5
    d.loc[rows, panel + "_detected"] = 2


class CellQualityTests(unittest.TestCase):
    def test_markers_and_competing_signals(self):
        d = fake_cells()
        activate(d, [0, 1, 2, 3], "fibroblast")
        activate(d, [1, 4], "epithelial")
        activate(d, [2], "contractile")
        d.loc[3, "author_cell_type"] = "Myofibroblast"
        d.loc[3, "is_caf"] = False
        d.loc[5, "ambiguous_specimen"] = True
        x = classify(d)
        self.assertEqual(x.index[x.supported_caf].tolist(), [0, 2])
        self.assertEqual(x.index[x.extra_myofibroblast].tolist(), [3])
        self.assertEqual(x.index[x.mixed_lineage].tolist(), [1])
        self.assertEqual(x.marker_call.iloc[4], "epithelial")
        self.assertFalse(x.selected_caf.iloc[4])
        self.assertFalse(x.qc_pass.iloc[5])
        self.assertTrue(x.selected_caf.iloc[6])
        self.assertEqual(x.marker_call.iloc[6], "weak")
        self.assertTrue(x.expanded_caf.equals(x.selected_caf | x.extra_myofibroblast))
        self.assertEqual(aggregate(x, ["patient_id"]).cells.sum(), len(x))

    def test_robust_sample_specific_thresholds(self):
        d = fake_cells()
        d.loc[0, "counts"] = 299
        d.loc[1, "genes_detected"] = 199
        d.loc[2, "mito_umi"] = 101
        d.loc[3, ["counts", "genes_detected"]] = [10000, 4000]
        d.loc[10:, ["counts", "genes_detected", "mito_umi"]] = [10000, 4000, 0]
        d.loc[10:, "gsm"] = "GSM2"
        x = classify(d)
        self.assertEqual(x.index[x.low_complexity].tolist(), [0, 1])
        self.assertEqual(x.index[x.high_mito].tolist(), [2])
        self.assertEqual(x.index[x.high_complexity].tolist(), [3])
        self.assertTrue(x.qc_pass.iloc[10:].all())
        self.assertFalse(x.mito_observed.iloc[10:].any())

    def test_only_audit_prespecified_broad_types(self):
        with self.assertRaises(ValueError):
            annotation("Unknown source label")
        for label in ["CAFs (PI16+)", "CAFs (COL11A1+)", "CAFs (CA12+)"]:
            self.assertEqual(annotation(label), "CAF")
        self.assertFalse(set().union(*PANELS.values()) & FORBIDDEN)
        d = fake_cells()
        d.loc[2, "is_caf"] = False
        with self.assertRaises(ValueError):
            classify(d)

    def test_sparse_counts_and_block_invariance(self):
        markers = list(MITO) + [g for panel in PANELS.values() for g in panel]
        x = np.zeros((3, len(markers)), dtype=np.int32)
        x[:, :2] = [[3, 5], [9, 0], [1, 0]]
        x[1, markers.index("DCN")] = 4
        obs = fake_cells(3).set_index("atlas_id")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "toy.h5ad"
            ad.AnnData(X=csr_matrix(x), obs=obs, var=pd.DataFrame(index=markers)).write_h5ad(path)
            d = extract(path, block=1)
            pd.testing.assert_frame_equal(d, extract(path, block=3))
        self.assertEqual(d.mito_umi.tolist(), [8, 9, 1])
        self.assertEqual(d.mito_detected.tolist(), [2, 1, 1])
        self.assertEqual(d.fibroblast_umi.tolist(), [0, 4, 0])
        self.assertTrue(np.allclose(d.mapped_fraction, [0.008, 0.013, 0.001]))
