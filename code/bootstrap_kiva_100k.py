"""Paired, month-stratified bootstrap of the pooled Q3 2013 allocation study.

Run beside kiva_100k_loan_allocations.csv. No AI calls or model retraining.
Every resample contains 100 draws per month, with replacement. Both strategies
face the same resampled pool and each receives one pooled $100,000 budget.
Repeated draws represent repeated hypothetical opportunities, not new real loans.
Percentiles are recomputed over all 300 draws, never separately by month.

Intervals describe sampling uncertainty conditional on fixed scoring models,
the lender-preference proxy and this allocation rule. They do not establish
causal superiority, measure realized impact, or include scoring uncertainty.
Loan-level resampling does not account for shared partner/country dependence.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BUDGET = 100_000.0
METRICS = [
    "raw_impact",
    "impact_percentile",
    "predicted_default_risk_pct",
    "vulnerability_score",
    "historical_defaults_funded",
    "capital_to_historical_defaults",
    "historical_default_capital_rate_pct",
]
LOWER_IS_BETTER = {
    "predicted_default_risk_pct",
    "historical_defaults_funded",
    "capital_to_historical_defaults",
    "historical_default_capital_rate_pct",
}


def allocate(requested, order):
    # Full requests in order, with a possible partially funded final request.
    prior = np.r_[0.0, np.cumsum(requested[order])[:-1]]
    result = np.zeros(len(requested))
    result[order] = np.minimum(requested[order], np.maximum(BUDGET - prior, 0))
    if not np.isclose(result.sum(), BUDGET, atol=0.01, rtol=0):
        raise ValueError("A candidate pool cannot absorb the full $100,000 budget.")
    return result


def compare(data, indices):
    pool = data.iloc[indices].reset_index(drop=True)
    impact = pool.raw_final_impact_score.rank(method="average", pct=True).to_numpy() * 100
    repayment = pool.predicted_repayment_probability.rank(method="average", pct=True).to_numpy() * 100
    composite = (impact + repayment) / 2
    ids = pool.loan_id.to_numpy()
    position = np.arange(len(pool))
    # np.lexsort's last key has highest priority; position resolves duplicate draws.
    model_order = np.lexsort((position, ids, -repayment, -impact, -composite))
    lender_order = np.lexsort((position, ids, -pool.lender_count.to_numpy(),
                              -pool.historical_funding_percentage.to_numpy(),
                              -pool.funding_velocity_dollars_per_hour.to_numpy()))
    requested = pool.loan_amount.to_numpy()
    lender = allocate(requested, lender_order)
    model = allocate(requested, model_order)
    values = np.column_stack((pool.raw_final_impact_score.to_numpy(), impact,
                              100 * (1 - pool.predicted_repayment_probability.to_numpy()),
                              pool.vulnerability_score.to_numpy()))

    actual = pool.actual_default.to_numpy(dtype=float)
    known = np.isin(actual, [0.0, 1.0])
    defaulted = actual == 1.0

    def portfolio(allocation):
        weighted = allocation @ values / BUDGET
        receives = allocation > 0.01
        default_capital = allocation[defaulted].sum()
        known_capital = allocation[known].sum()
        outcome_values = np.array([
            np.count_nonzero(receives & defaulted),
            default_capital,
            100 * default_capital / known_capital if known_capital else np.nan,
        ])
        return np.r_[weighted, outcome_values]

    return portfolio(lender), portfolio(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("kiva_100k_loan_allocations.csv"))
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.resamples < 2:
        raise ValueError("Use at least two resamples.")
    data = pd.read_csv(args.input, low_memory=False)
    numeric = ["loan_id", "loan_amount", "raw_final_impact_score",
               "predicted_repayment_probability", "vulnerability_score",
               "lender_count", "historical_funding_percentage",
               "funding_velocity_dollars_per_hour", "actual_default"]
    missing = sorted(set(numeric + ["cohort"]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}. Use the $100k allocation CSV.")
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    complete_numeric = [column for column in numeric if column != "actual_default"]
    if not np.isfinite(data[complete_numeric].to_numpy()).all():
        raise ValueError("Required numeric fields must be complete and finite.")
    if not data.actual_default.dropna().isin([0, 1]).all():
        raise ValueError("actual_default must contain only 0, 1, or missing values.")
    if data.loan_id.duplicated().any():
        raise ValueError("Original input must contain unique loan IDs.")
    expected = {"2013-07": 100, "2013-08": 100, "2013-09": 100}
    if data.cohort.value_counts(dropna=False).to_dict() != expected:
        raise ValueError("Expected 100 loans each from July, August and September 2013.")
    if not data.loan_amount.gt(0).all():
        raise ValueError("Loan requests must be positive.")
    if not data.predicted_repayment_probability.between(0, 1).all():
        raise ValueError("Repayment probabilities must lie between 0 and 1.")
    if not data.historical_funding_percentage.between(0, 1).all():
        raise ValueError("Historical funding fractions must lie between 0 and 1.")
    if (data.funding_velocity_dollars_per_hour < 0).any():
        raise ValueError("Funding velocities cannot be negative.")

    lender_point, model_point = compare(data, np.arange(len(data)))
    strata = [np.flatnonzero(data.cohort.eq(month).to_numpy()) for month in expected]
    rng = np.random.default_rng(args.seed)
    rows = []
    print(f"Running {args.resamples:,} paired resamples; one $100,000 budget per strategy.", flush=True)
    for iteration in range(args.resamples):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        lender, model = compare(data, indices)
        row = {"resample": iteration + 1}
        for j, metric in enumerate(METRICS):
            row[f"lender_{metric}"] = lender[j]
            row[f"model_{metric}"] = model[j]
            row[f"difference_{metric}"] = model[j] - lender[j]
        rows.append(row)
        if (iteration + 1) % 1000 == 0:
            print(f"Completed {iteration + 1:,}/{args.resamples:,}", flush=True)

    draws = pd.DataFrame(rows)
    summary = []
    for j, metric in enumerate(METRICS):
        differences = draws[f"difference_{metric}"]
        low, high = np.quantile(differences, [0.025, 0.975])
        favorable = differences.lt(0) if metric in LOWER_IS_BETTER else differences.gt(0)
        summary.append({"metric": metric, "lender_original": lender_point[j],
                        "model_original": model_point[j],
                        "difference_original_model_minus_lender": model_point[j] - lender_point[j],
                        "bootstrap_mean_difference": differences.mean(),
                        "difference_ci_95_low": low, "difference_ci_95_high": high,
                        "resamples_favorable_pct": 100 * favorable.mean()})
    summary = pd.DataFrame(summary)
    draws.to_csv("kiva_100k_bootstrap_resamples.csv", index=False)
    summary.to_csv("kiva_100k_bootstrap_summary.csv", index=False)
    print("\nPAIRED DIFFERENCES: MODEL MINUS LENDER")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    joint = (draws.difference_impact_percentile.gt(0)
             & draws.difference_predicted_default_risk_pct.lt(0)).mean() * 100
    print(f"\nResamples with both higher impact percentile and lower predicted risk: {joint:.2f}%")
    print("Risk values are percentages; risk differences and intervals are percentage points.")
    print("Impact percentile differences are percentile points, not percent more real impact.")
    print("Favorable resample percentages are descriptive stability measures, not p-values.")
    print("Historical default counts count resampled loan opportunities, including repeated draws.")
    print("Historical default-capital rates exclude expired loans with unknown repayment outcomes.")
    print("95% percentile intervals condition on fixed scores and the preference proxy.")
    print("Saved: kiva_100k_bootstrap_summary.csv and kiva_100k_bootstrap_resamples.csv")


if __name__ == "__main__":
    main()
