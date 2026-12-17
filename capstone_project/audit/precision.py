"""Illustrative planning from audited denominators. No outcome associations or fitted models.

Riley et al., BMJ 2020;368:m441, box 1 and figures 2, 3, 5.
Penn State STAT 505 lesson 5, Fisher's transformation.
"""
from math import atanh, ceil, exp, log, log1p, sqrt, tanh
import json

from audit.cohorts import FROZEN


def logistic_plan(prevalence, parameters, cox_snell):
    """B1–B4, using nominal candidate slopes, 0.05 margins and shrinkage 0.90."""
    if not (0 < prevalence < 1 and 1 <= parameters < 30):
        raise ValueError("Outside range for planning approximation")
    p = min(prevalence, 1 - prevalence)
    maximum = 1 - exp(2 * (p * log(p) + (1 - p) * log1p(-p)))
    if not 0 < cox_snell < min(0.90, maximum):
        raise ValueError("Infeasible anticipated Cox-Snell R squared")

    def required(s):
        return ceil(parameters / ((s - 1) * log1p(-cox_snell / s)))

    sizes = dict(
        B1_prevalence=ceil(1.96**2 * p * (1 - p) / 0.05**2),
        B2_probability_error=ceil(exp((-0.508 + 0.259 * log(p) + 0.504 * log(parameters)
                                       - log(0.05)) / 0.544)),
        B3_shrinkage=required(0.90),
        B4_optimism=required(cox_snell / (cox_snell + 0.05 * maximum)),
    )
    return dict(**sizes, maximum=max(sizes.values()))


def illustrative_interval(n, r=0.50):
    """Approximate 95% interval for a hypothetical unadjusted Pearson correlation."""
    if n <= 3 or abs(r) >= 1:
        raise ValueError("Invalid correlation example")
    return [round(tanh(atanh(r) + z / sqrt(n - 3)), 3) for z in [-1.96, 1.96]]


def scenarios():
    counts = json.loads(FROZEN.read_text(encoding="utf8"))
    trial = counts["ispy2"]
    p = trial["pcr"] / trial["patients"]
    sizes = counts["wu_naive_pairs_by_minimum_caf"]
    return {
        "warning": "Planning scenarios only. All correlations and R squared values are assumed.",
        "trial_16_slopes_by_assumed_Cox_Snell_R2": {
            f"{x:.2f}": logistic_plan(p, 16, x) for x in [0.10, 0.15, 0.20]},
        "Wu_hypothetical_Pearson_r_0.50_by_pairs": {
            str(n): illustrative_interval(n) for n in sorted(set(sizes.values()))},
    }


if __name__ == "__main__":
    print(json.dumps(scenarios(), indent=2))
