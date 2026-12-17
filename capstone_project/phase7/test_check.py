"""Tests for the no-install aggregate check, with deliberate in-memory errors."""
import pytest

from phase7 import check


def test_compare_all_trials(capsys):
    check.main()
    result = capsys.readouterr().out
    assert "380 model-repeat rows, 19 summaries and 25 contrasts" in result
    assert "ridge_drop_id_myeloid" in result and "ridge_drop_stroma" in result
    assert "44 genes" in result and "0.7711" in result


@pytest.mark.parametrize("error", ["duplicate", "missing", "count", "nonfinite", "order"])
def test_detect_inconsistent_inputs(error):
    rows = check.read(check.ROOT/"clinical/metrics.tsv")
    if error == "duplicate":
        rows[1] = rows[0]
    elif error == "missing":
        rows.pop()
    elif error == "count":
        rows[1]["n"] = "954"
    elif error == "nonfinite":
        rows[1]["roc_auc"] = "nan"
    elif error == "order":
        reversed_rows = check.summarize(reversed(rows))
        assert reversed_rows == check.summarize(rows)
        return
    with pytest.raises(ValueError):
        check.summarize(rows)


def test_omission_direction_is_not_reversed(monkeypatch):
    read = check.read

    def modified(path):
        rows = read(path)
        if path.name == "paired.tsv":
            found = next(r for r in rows if r["reference"] == "ridge_drop_immune")
            found["brier_gain"] = str(-float(found["brier_gain"]))
        return rows

    monkeypatch.setattr(check, "read", modified)
    with pytest.raises(ValueError, match="ridge_drop_immune vs ridge_M3 brier_gain"):
        check.replay()
