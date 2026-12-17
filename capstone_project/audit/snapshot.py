"""Verify the frozen phase 1 output inventory without changing the reference."""
import gzip
import hashlib
import json
from pathlib import Path

REFERENCE = Path("evidence/phase1.json")


def fingerprint(path):
    digest = hashlib.sha256()
    if path.suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf8"))
        digest.update(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode("utf8"))
        return {"sha256": digest.hexdigest()}
    loader = gzip.open if path.suffix == ".gz" else open
    lines = 0
    with loader(path, "rb") as stream:
        for line in stream:
            lines += 1
            digest.update(line.replace(b"\r\n", b"\n"))
    if not lines:
        raise ValueError(f"Empty output {path}")
    return {"sha256": digest.hexdigest(), "data_lines": lines - 1}


def inventory():
    paths = sorted(Path("data/derived").rglob("*.tsv*")) + sorted(Path("reports").glob("*.json"))
    return {p.as_posix(): fingerprint(p) for p in paths if p.is_file()}


def check_snapshot():
    baseline = json.loads(REFERENCE.read_text(encoding="utf8"))
    results = inventory()
    diffs = [key for key in sorted(baseline.keys() | results.keys())
             if baseline.get(key) != results.get(key)]
    if diffs or not results:
        raise ValueError(f"Phase 1 inventory mismatch. Inspect these outputs before continuing: {diffs}")
    print(f"All {len(results)} normalized outputs match {REFERENCE}.")


if __name__ == "__main__":
    check_snapshot()
