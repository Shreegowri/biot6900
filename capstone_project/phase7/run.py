"""Rebuild the final analysis after the data audit and Phases 2, 3 and 3B.

This run checks the results against the tables in evidence/phase7/
and stops at the first difference.

python -m phase7.run --jobs 4     # includes re-reading the spatial archive
python -m phase7.run --verify     # verify an existing local run
python -m pytest -q phase7        # offline checks of the aggregate release
"""
import argparse
import subprocess
import sys

from phase7.common import OUT, PUBLIC, require

BIO = ["concordance","coverage","global_scores","identity","identity_candidates","identity_competitors","identity_folds","identity_holdout","identity_recurrence","identity_scores","identity_tuning","nmf","nmf_quality","nmf_refits","registry","selected","spatial","transfer","wu","wu_lineages","wu_sensitivity","wu_simulated","wu_support"]
CLIN = ["metrics", "summary", "paired", "subgroups"]
TARGETS = ["targets.tsv", "targets_lineages.tsv"]


def validate(files):
    for f in files:
        a = (OUT/f).read_text(encoding="utf8")
        b = (PUBLIC/f).read_text(encoding="utf8")
        require(a==b, "Investigate numeric drift or changed inputs: "+f)


def run(module,*args):
    print("Running", module,flush=True)
    subprocess.run([sys.executable,"-X","utf8","-m","phase7."+module,*args],check=True)


def main(jobs, verify):
    if not verify:
        run("markers")
        run("nmf","--jobs",str(min(jobs,9)))
        run("concordance")
        run("transfer")
        run("wu")
        run("spatial","--jobs",str(min(jobs,4)))
        run("registry")
    validate([k+".tsv" for k in BIO]+["lock.json"])
    # The gene-level follow-up reads the frozen selection and never changes
    # panel eligibility, prediction features or the original clinical lock.
    if not verify:
        run("targets")
    validate(TARGETS)
    if not verify:
        run("clinical","--jobs",str(jobs))
    run("verify_clinical")
    run("evaluate")
    validate(["clinical/"+k+".tsv" for k in CLIN]+["clinical/audit.json"])
    print("Biological and clinical aggregate checks passed.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=range(1,17),default=4)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    main(args.jobs,args.verify)
