"""Synthetic WUSTL screen fixtures. No data downloads or patient matching."""
import io
import json
import unittest

import pandas as pd

from phase3b import htan


def fake():
    d = pd.DataFrame({"Sample_ID": ["a_S1", "a_S2", "b_M1", "c_S1"],
                      "Case": ["a", "a", "b", "c"],
                      "Bulk_RNA": [True, True, False, True],
                      "snRNA": [False, True, False, True],
                      "scRNA": [True, False, True, True],
                      "Treatment": ["None", "None", "none", "none"],
                      "Treatment_notes": ["NA", "NA", "na", "NA"],
                      htan.M_STAGE: ["cM0", "cM0", "cM0", "NA"]})
    sc = pd.DataFrame({"Unnamed: 0": ["CAF", "mCAF", "vCAF", "cCAF"],
                       "c_S1": [0, 0, 0, 0], "a_S1": [15, 4, 1, 1], "b_M1": [1, 0, 0, 0]})
    sn = pd.DataFrame({"Cell Type": ["dCAF", "mCAF", "vCAF", "cCAF"],
                       "a_S2": [20, 0, 0, 0], "c_S1": [5, 0, 0, 0]})
    return d, pd.Series(["b", "c", "a"]), {"scRNA": sc, "snRNA": sn}


class HtanScreen(unittest.TestCase):
    def test_do_not_sum_assays_or_join_by_order(self):
        frame = htan.annotate(*fake())
        self.assertEqual(frame.scRNA_caf.iat[0], 21)
        self.assertTrue(pd.isna(frame.scRNA_caf.iat[1]))
        self.assertEqual(frame.scRNA_caf.iat[3], 0)
        self.assertTrue(frame.m1_sample.iat[2])
        self.assertFalse(frame.m1_category.iat[2])
        self.assertFalse(frame.same_sample.iat[2])
        self.assertTrue(frame.screen_eligible.iat[3])
        support = htan.support(frame, 20)
        self.assertEqual(support["either"], {"samples": 2, "cases": 1})
        self.assertEqual(support["both_same_sample"]["cases"], 0)
        self.assertEqual(support["both_assays_unique_cases"], 1)
        self.assertEqual(htan.support(frame, 40)["either"]["cases"], 0)
        json.dumps(htan.summarize(frame), allow_nan=False)

    def test_prior_note_and_m_category_exclusions(self):
        d, cases, tables = fake()
        alias = next(iter(htan.PRIOR))
        d.loc[d.Case.eq("c"), "Treatment_notes"] = htan.PRIOR[alias].upper()
        d.loc[d.Case.eq("c"), "Case"] = alias
        d.loc[d.Case.eq("a"), htan.M_STAGE] = "pM1"
        frame = htan.annotate(d, cases.replace({"c": alias}), tables)
        self.assertFalse(frame.screen_eligible.any())
        self.assertEqual(frame.prior_breast_treatment.sum(), 1)
        self.assertNotIn("Treatment_notes", frame.columns)

    def test_changed_treatment_text_requires_review(self):
        d, cases, tables = fake()
        d.loc[3, "Treatment_notes"] = "unreviewed"
        with self.assertRaisesRegex(ValueError, "treatment note"):
            htan.annotate(d, cases, tables)

    def test_assay_flags_and_keys(self):
        d, cases, tables = fake()
        d.loc[2, "snRNA"] = True
        with self.assertRaisesRegex(ValueError, "sample keys"):
            htan.annotate(d, cases, tables)
        with self.assertRaisesRegex(ValueError, "case axes"):
            htan.annotate(d, cases.iloc[1:], tables)

    def test_bad_count_rejected(self):
        d, cases, tables = fake()
        tables["scRNA"].loc[0, "a_S1"] = -1
        with self.assertRaisesRegex(ValueError, "count"):
            htan.annotate(d, cases, tables)

    def test_chunked_portal_inventory(self):
        rows = [{"HTANDataFileID": "HTA12_A", "atlasid": "HTA12", "Component": "BulkRNA-seqLevel1",
                 "nested": {"literal": "braces }],[ and Unicode γ"}},
                {"HTANDataFileID": "HTA12_A", "atlasid": "another", "Component": "irrelevant"}]
        text = json.dumps({"files": rows, "other": []}, ensure_ascii=False, separators=(",", ":"))
        stream = htan.file_rows(io.StringIO(text), chunk_size=7)
        records = [{"DOI": htan.DOI, "HTAN Center ID": "HTA12", htan.FILE_IDS: ["HTA12_A"]}]
        self.assertEqual(htan.publication_components(records, stream), {"BulkRNA-seqLevel1": 1})
        with self.assertRaisesRegex(ValueError, "Unlinked"):
            htan.publication_components(records, rows[1:])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            htan.publication_components(records, [rows[0], rows[0]])
        with self.assertRaisesRegex(ValueError, "one WUSTL"):
            htan.publication_components(records * 2, rows)

    def test_truncated_portal_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(htan.file_rows(io.StringIO('{"files":[{"bad":')))
