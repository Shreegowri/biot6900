"""Rebuild the discovery study, including the original and corrected populations."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def execute(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable,"-X","utf8",*args], check=True)


def model_steps(initial):
    flags = ["--initial"] if initial else []
    for step in ("trajectory","nmf","bridge"):
        execute("-m","phase2.fit",step,*flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Retrieve additional source verification files")
    parser.add_argument("--jobs", choices=[1,2],type=int,default=1,
                        help="Use 2 for concurrent fitting of the two separate populations")
    args = parser.parse_args()
    if Path.cwd().resolve()!=Path(__file__).resolve().parents[1] or sys.version_info[:2]!=(3,12) or not __debug__:
        raise SystemExit("Use unoptimized Python 3.12 from the project root.")
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS",
                 "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONHASHSEED"]="0"
    os.environ["MPLBACKEND"]="Agg"
    execute("-m","pytest","-q")
    execute("-m","audit.snapshot")
    for step in ("input","qc","select"):
        execute("-m", f"phase2.{step}")
    for step in ("wang","pal"):
        execute("-m", f"phase2.{step}", *(["--fetch"] if args.fetch else []))
    execute("-m","phase2.fit","isolate")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(model_steps,[True,False]))
    execute("-m","phase2.verify")
    execute("-m","phase2.figures")
    print("Phase 2 reproduced. No patient response model was fitted.")


if __name__ == "__main__":
    main()
