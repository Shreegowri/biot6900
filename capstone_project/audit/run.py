"""Rebuild Phase 1, checking frozen sources, tests, and the published inventory."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

from audit.cohorts import check_cohorts
from audit.fetch import verify
from audit.snapshot import check_snapshot

STEPS = ("atlas", "barcodes", "wu", "ispy", "hatzis", "similarity", "crosswalk", "timing")


def execute(*args):
    subprocess.run([sys.executable, "-X", "utf8", *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Retrieve missing sources over HTTPS")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or not __debug__:
        raise SystemExit("Use Python 3.12 without optimization (-O).")
    if Path(__file__).resolve().parents[1] != Path.cwd().resolve():
        raise SystemExit("Run from the project root.")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    execute("-m", "pytest", "-q")
    execute("-c", "import scanpy, anndata, sklearn, xgboost, statsmodels.api")
    verified = verify(online=args.fetch)
    print(f"Verified {len(verified)} inputs.", flush=True)
    for step in STEPS:
        print(f"\nRebuilding {step}", flush=True)
        execute("-m", f"audit.{step}")
    check_snapshot()
    check_cohorts()
    print("Phase 1 complete. No prediction models were fitted.")


if __name__ == "__main__":
    main()
