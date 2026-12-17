"""Synthetic checks of the diffusion workflow without any atlas access."""
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from phase2 import trajectory as t


def synthetic():
    studies = sorted(t.STUDIES)[:3]
    obs = pd.DataFrame({"batch": studies, "donor_id": ["a", "b", "c"], "selected_caf": True,
                        "author_cell_type": "opaque", "raw_row": range(3)},
                       index=["cell1", "cell2", "cell3"])
    obs["patient_id"] = obs.batch + "::" + obs.donor_id
    genes = t.EXCLUDE + ["SYNTH1", "SYNTH2"]
    return ad.AnnData(sparse.csr_matrix(np.ones((3, len(genes)))), obs=obs, var=pd.DataFrame(index=genes))


class TestTrajectory(unittest.TestCase):
    def test_joint_sampling(self):
        table = pd.DataFrame({"patient_id": ["A"] * 140 + ["B"] * 3,
                              "batch": "study", "donor_id": ["a"] * 70 + ["b"] * 70 + ["c"] * 3})
        df = t.balance(table)
        self.assertEqual(df.patient_id.value_counts().to_dict(), {"A": 120, "B": 3})
        self.assertTrue(df.equals(t.balance(table.iloc[::-1])))

    def test_multiple_studies_rejected(self):
        with self.assertRaisesRegex(ValueError, "spans"):
            t.balance(pd.DataFrame({"patient_id": ["a", "a"], "batch": ["1", "2"]}))

    def test_reserved_counts_cannot_influence_graph_or_depth(self):
        data = synthetic()
        obs, x, names, _, _ = t.prepare(data)
        data.X[:, :len(t.EXCLUDE)] = 500
        obs_b, y, names_b, _, _ = t.prepare(data)
        self.assertEqual(list(names), ["SYNTH1", "SYNTH2"])
        self.assertTrue(names.equals(names_b))
        self.assertTrue(obs.graph_umis.equals(obs_b.graph_umis))
        self.assertEqual((x != y).nnz, 0)

    def test_holdout_rejected(self):
        data = synthetic()
        data.obs.loc["cell1", "batch"] = "wu_natgen_2021"
        with self.assertRaisesRegex(ValueError, "holdout"):
            t.prepare(data)

    def test_no_graph_bridge(self):
        pc = np.r_[np.arange(30), np.arange(40) + 200][:, None].astype(float)
        union, _, _ = t.knn_graph(pc, 4)
        n, labels, largest = t.components(union)
        self.assertEqual(n, 2)
        keep = labels == largest
        self.assertEqual(keep.sum(), 40)
        coords, eig = t.diffusion(union[keep][:, keep], modes=4)
        self.assertEqual(coords.shape, (40, 4))
        self.assertTrue(np.all(np.diff(eig) <= 0) and eig.max() < 1)
        self.assertGreater(np.linalg.norm(coords[-1]-coords[0]), np.linalg.norm(coords[1]-coords[0]))

    def test_avoid_reusing_root_patient(self):
        who = np.array(["a", "a", "b", "c", "c"])
        i = t.anchor(np.arange(5)[:, None], np.ones(5), who, avoid="a")
        self.assertNotEqual(who[i], "a")

    def test_endpoint_unit_and_quarter_size(self):
        d = pd.DataFrame(dict(patient_id=np.repeat(list("abc"), [20, 20, 19]), batch="batch",
                              pseudotime=np.arange(59), heldout_matrix=np.arange(59),
                              heldout_resident=np.zeros(59), graph_umis=np.arange(59)+1))
        summary = t.changes(t.patient_table(d, "a"))
        self.assertEqual(summary["eligible"], 1)
        self.assertEqual(summary["delta_balance"], 15)
        d.loc[20, "pseudotime"] = np.nan
        self.assertEqual(t.changes(t.patient_table(d, "a"))["eligible"], 0)

    def test_opposite_root(self):
        d = pd.DataFrame(dict(patient_id=np.repeat(list("abc"), 20), batch="batch",
                              pseudotime=np.arange(60), reverse=-np.arange(60)))
        result, detail = t.compare(d, d.iloc[::-1], "a", "b", column="reverse")
        self.assertEqual(detail.patient_id.tolist(), ["c"])
        self.assertAlmostEqual(result["median_rho"], 1)

    def test_no_upgrade_for_unstable_refit(self):
        stats = dict(connected=90, sampled=100, eligible=20, fraction_positive=0.60)
        rows = [dict(comparison=k, median_rho=r) for k, r in
                [("alternate", .7), ("reverse", .5), ("omit_study", .59)]]
        checks = t.classify(stats, rows)
        self.assertFalse(checks["omit_study"])
        self.assertTrue(checks["alternate"] and checks["reverse"])
