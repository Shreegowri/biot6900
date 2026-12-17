"""Synthetic integrity checks. No real expression outcomes are used."""
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

import pandas as pd

from audit.wu import BULK, COORDS, check_keys, counts, join_positions, match_columns, read_bulk


def toy(lines, dims="3 2 3"):
    return io.BytesIO(f"%%MatrixMarket matrix coordinate integer general\n{dims}\n{lines}".encode())


class TestMatrix(unittest.TestCase):
    def test_streamed_columns_match_shuffled_metadata(self):
        data = counts(toy("2 1 7\n3 1 2\n1 2 6"), block_bytes=5)
        frame = pd.DataFrame({"nCount_RNA": [6, 9], "nFeature_RNA": [1, 2]}, index=["B", "A"])
        result = match_columns(["A", "B"], frame, data)
        self.assertEqual(result.index.tolist(), ["A", "B"])
        self.assertEqual(result.matrix_counts.tolist(), [9, 6])
        self.assertTrue(result.matches_nCount.all() and result.matches_nFeature.all())
        self.assertEqual(data[2].tolist(), [1, 1, 1])

    def test_reject_corrupt_triplets(self):
        for text in ["1 1 2\n1 1 4\n2 2 2\n", "1 1 2\n2 1 -1\n1 2 3\n",
                     "1 1 2\n4 1 1\n1 2 3\n", "1 1 2\n2 1 3\n",
                     "1 1 2\n2 1 2\n1 2 1.5\n"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                counts(toy(text), block_bytes=5)

    def test_distinct_ids_and_orphans(self):
        with self.assertRaises(ValueError):
            check_keys(["A", "A"], "bulk headers")
        with self.assertRaises(ValueError):
            match_columns(["A", "C"], pd.DataFrame(index=["A", "B"]), ([], [], []))


class TestBulk(unittest.TestCase):
    def make_bulk(self, data):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        with tarfile.open(root / BULK, "w:gz") as tf:
            entry = tarfile.TarInfo(BULK[:-3])
            entry.size = len(data)
            tf.addfile(entry, io.BytesIO(data))
        return read_bulk(root)

    def test_preserve_fractional_measurements(self):
        result = self.make_bulk(b"Genes\tA\tB\ngene1\t2.5\t0.1\n")
        self.assertEqual(result.loc["gene1", "A"], 2.5)

    def test_duplicate_headers_fail_before_reader_can_rename(self):
        with self.assertRaisesRegex(ValueError, "bulk sample headers"):
            self.make_bulk(b"Genes\tA\tA\ngene1\t2.5\t0.1\n")


class TestSpatial(unittest.TestCase):
    def setUp(self):
        self.positions = pd.DataFrame([[1, 1, 1, 50, 20], [0, 2, 2, 80, 50]],
                                      columns=COORDS[1:], index=["A-1", "B-1"])
        self.spots = pd.DataFrame({"patientid": ["x"], "subtype": ["ER"],
                                   "Classification": ["Stroma"]}, index=["A-1"])

    def test_scoped_spot_match(self):
        joined = join_positions("x", self.spots, self.positions)
        self.assertEqual(joined.section_id.tolist(), ["x"])
        self.assertEqual(joined.pxl_row_in_fullres.tolist(), [50])
        with self.assertRaises(ValueError):
            join_positions("y", self.spots, self.positions)
        with self.assertRaises(ValueError):
            join_positions("x", self.spots, self.positions.drop("A-1"))

    def test_reject_duplicate_coordinates_and_off_tissue(self):
        dup = self.positions.copy()
        dup.loc["B-1"] = dup.loc["A-1"]
        with self.assertRaises(ValueError):
            join_positions("x", self.spots, dup)
        self.positions.loc["A-1", "in_tissue"] = 0
        with self.assertRaises(ValueError):
            join_positions("x", self.spots, self.positions)
        self.spots.loc["A-1", "Classification"] = "NA"
        joined = join_positions("x", self.spots, self.positions)
        self.assertFalse(joined.on_tissue_with_label.any())
