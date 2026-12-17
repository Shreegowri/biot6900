"""Rebuild the two accession screens, identity audit and spatial analysis offline."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    if not __debug__ or sys.version_info[:2]!=(3,12) or Path.cwd().resolve()!=Path(__file__).resolve().parents[1]:
        raise SystemExit("Run unoptimized Python 3.12 from the project root.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch",action="store_true",help="Retrieve missing source files")
    cli.add_argument("--jobs",choices=range(1,5),type=int,default=1,help="Concurrent spatial matrix readers")
    cli.add_argument("--reuse-extraction",action="store_true",
                     help="Verify and reuse existing count tables, still requiring the source files")
    args = cli.parse_args()
    os.environ.update(PYTHONHASHSEED="0",MPLBACKEND="Agg",OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    for cmd in ["pytest -q","audit.snapshot","phase2.verify","phase3.verify"]:
        subprocess.run([sys.executable,"-X","utf8","-m",*cmd.split()],check=True)
    from phase3b import sources, htan, fu, linkage, nuclei, wang, spatial, figure, verify
    from phase3b.paths import OUT
    sources.prepare(args.fetch)
    if args.reuse_extraction:
        wang.verify(args.fetch)
        nuclei.prepare(args.fetch)
        verify.extraction()
    else:
        cmd = ["phase3b.wang","--jobs",str(args.jobs)] + (["--fetch"] if args.fetch else [])
        subprocess.run([sys.executable,"-X","utf8","-m",*cmd],check=True)
        sources.write(OUT/"nuclei.json",nuclei.extract(args.fetch))
        verify.extraction()
    print("Screening publication files and specimen-level links.",flush=True)
    htan.screen_htan()
    fu.screen_fu()
    linkage.check_links()
    spatial.run()
    verify.check()
    figure.render()
    print("Phase 3B reproduced. No new paired patients admitted. No clinical fitting.")


if __name__ == "__main__":
    main()
