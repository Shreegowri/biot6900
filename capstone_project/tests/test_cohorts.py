"""Synthetic examples for cohort summaries and common leakage paths."""
import pandas as pd
import pytest

from audit.cohorts import depth, flag, response
from audit.snapshot import fingerprint


def test_same_patient_twice_and_missing_response_are_rejected():
    with pytest.raises(ValueError, match="repeated"):
        response(pd.DataFrame({"patient_id": ["001", "001"], "pcr": ["1", "1"]}))
    with pytest.raises(ValueError, match="Unknown"):
        response(pd.DataFrame({"patient_id": ["001", "002"], "pcr": ["1", ""]}))


def test_boolean_strings_need_explicit_parsing():
    assert flag(pd.DataFrame({"ok": ["True", "False"]}), "ok").tolist() == [True, False]
    with pytest.raises(ValueError):
        flag(pd.DataFrame({"ok": [""]}), "ok")


def test_depth_and_state_cooccurrence_are_jointly_counted():
    counts = depth(pd.DataFrame({"col11a1": [1, 0, 10], "pi16": [1, 8, 1],
                                 "caf": [10, 50, 61], "cells": [12, 100, 101]}))
    assert counts["both_states"] == 2
    assert counts["by_minimum_caf"]["50"] == {"groups": 2, "both_states": 1}


def test_snapshot_ignores_line_endings_but_detects_row_reordering(tmp_path):
    path = tmp_path / "demo.tsv"
    path.write_bytes(b"id\r\n1\r\n2\r\n")
    original = fingerprint(path)
    path.write_bytes(b"id\n1\n2\n")
    assert original == fingerprint(path)
    path.write_bytes(b"id\n2\n1\n")
    assert original != fingerprint(path)
