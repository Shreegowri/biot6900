"""Recompute the held-out Wu study and enforce the frozen I-SPY2 restriction."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    if not __debug__ or Path.cwd().resolve()!=Path(__file__).resolve().parents[1] or sys.version_info[:2]!=(3,12):
        raise SystemExit("Use unoptimized Python 3.12 from the project root.")
    os.environ.update(PYTHONHASHSEED="0",MPLBACKEND="Agg",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
    for command in ["pytest -q","audit.snapshot","phase2.verify","phase3.trial","phase3.base",
                    "phase3.paired","phase3.spatial","phase3.targets","phase3.verify","phase3.figures"]:
        print(f"Running {command}",flush=True)
        subprocess.run([sys.executable,"-X","utf8","-m",*command.split()],check=True)
    print("Phase 3 reproduced. Clinical fitting remains pending.")


if __name__=="__main__":
    main()
