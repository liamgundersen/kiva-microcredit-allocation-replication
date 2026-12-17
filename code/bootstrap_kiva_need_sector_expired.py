"""Bootstrap sector, need, poverty and historical-status allocation shares.

Input: kiva_100k_loan_allocations.csv

Each paired resample draws 100 loans with replacement from each Q3 2013 month,
recomputes the global 300-loan percentiles, and gives both strategies one pooled
$100,000 budget. All reported differences are model minus lender in percentage
points of that budget. No AI calls or model retraining are performed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BUDGET = 100_000.0
TOLERANCE = 0.01


def allocate(requested: np.ndarray, order: np.ndarray) -> np.ndarray:
    prior = np.r_[0.0, np.cumsum(requested[order])[:-1]]
    allocation = np.zeros(len(requested), dtype=float)
    allocation[order] = np.minimum(
        requested[order], np.maximum(BUDGET - prior, 0.0)
    )
    if not np.isclose(allocation.sum(), BUDGET, atol=TOLERANCE, rtol=0):
        raise ValueError("A resampled candidate pool cannot absorb $100,000.")
    return allocation


def build_allocations(pool: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    impact = (
        pool["raw_final_impact_score"].rank(method="average", pct=True).to_numpy()
        * 100.0
    )
    repayment = (
        pool["predicted_repayment_probability"]
        .rank(method="average", pct=True)
        .to_numpy()
        * 100.0
    )
    overall = (impact + repayment) / 2.0
    ids = pool["loan_id"].to_numpy()
    position = np.arange(len(pool))
    model_order = np.lexsort((position, ids, -repayment, -impact, -overall))
    lender_order = np.lexsort(
        (
            position,
            ids,
            -pool["lender_count"].to_numpy(),
            -pool["historical_funding_percentage"].to_numpy(),
            -pool["funding_velocity_dollars_per_hour"].to_numpy(),
        )
    )
    requested = pool["loan_amount"].to_numpy()
    return allocate(requested, lender_order), allocate(requested, model_order)


def add_analysis_groups(data: pd.DataFrame) -> None:
    # Fixed, interpretable bands. Boundaries never change across resamples.
    data["vulnerability_band"] = pd.cut(
        data["vulnerability_score"],
        bins=[-np.inf, 2.0, 2.5, 3.0, 3.5, np.inf],
        right=False,
        labels=["below_2.0", "2.0_to_2.49", "2.5_to_2.99", "3.0_to_3.49", "3.5_or_higher"],
    ).astype(str)

    poverty = pd.cut(
        data["spid_poverty_rate"],
        bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        include_lowest=True,
        labels=["0_to_20_pct", "over_20_to_40_pct", "over_40_to_60_pct",
                "over_60_to_80_pct", "over_80_to_100_pct"],
    )
    data["spid_poverty_band"] = poverty.astype(object).where(
        poverty.notna(), "unknown"
    ).astype(str)
    data["historical_status"] = data["status"].str.strip().str.lower()


def share_rows(
    pool: pd.DataFrame,
    lender: np.ndarray,
    model: np.ndarray,
    categories: dict[str, list[str]],
    resample: int,
) -> list[dict[str, float | int | str]]:
    rows = []
    for dimension, category_values in categories.items():
        values = pool[dimension].astype(str).to_numpy()
        for category in category_values:
            mask = values == category
            lender_share = 100.0 * lender[mask].sum() / BUDGET
            model_share = 100.0 * model[mask].sum() / BUDGET
            rows.append({
                "resample": resample,
                "dimension": dimension,
                "category": category,
                "lender_capital_share_pct": lender_share,
                "model_capital_share_pct": model_share,
                "difference_percentage_points": model_share - lender_share,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("kiva_100k_loan_allocations.csv"))
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.resamples < 100:
        raise ValueError("Use at least 100 resamples.")

    data = pd.read_csv(args.input, low_memory=False)
    required = [
        "loan_id", "cohort", "loan_amount", "raw_final_impact_score",
        "predicted_repayment_probability", "funding_velocity_dollars_per_hour",
        "historical_funding_percentage", "lender_count", "sector", "status",
        "vulnerability_score", "spid_poverty_rate",
    ]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")
    if len(data) != 300 or data["loan_id"].duplicated().any():
        raise ValueError("Expected exactly 300 unique original loans.")

    numeric = [
        "loan_id", "loan_amount", "raw_final_impact_score",
        "predicted_repayment_probability", "funding_velocity_dollars_per_hour",
        "historical_funding_percentage", "lender_count", "vulnerability_score",
        "spid_poverty_rate",
    ]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    complete = [column for column in numeric if column != "spid_poverty_rate"]
    if not np.isfinite(data[complete].to_numpy()).all():
        raise ValueError("A required complete numeric field is missing or non-finite.")
    expected = {"2013-07": 100, "2013-08": 100, "2013-09": 100}
    if data["cohort"].value_counts(dropna=False).to_dict() != expected:
        raise ValueError("Expected 100 loans in each Q3 2013 month.")

    add_analysis_groups(data)
    dimensions = ["sector", "vulnerability_band", "spid_poverty_band", "historical_status"]
    categories = {
        dimension: sorted(data[dimension].astype(str).unique().tolist())
        for dimension in dimensions
    }

    lender_original, model_original = build_allocations(data)
    original = pd.DataFrame(share_rows(
        data, lender_original, model_original, categories, resample=0
    ))
    candidate_counts = {
        (dimension, category): int(data[dimension].astype(str).eq(category).sum())
        for dimension in dimensions for category in categories[dimension]
    }

    strata = [
        np.flatnonzero(data["cohort"].eq(month).to_numpy()) for month in expected
    ]
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, float | int | str]] = []
    print(f"Running {args.resamples:,} paired category resamples...", flush=True)
    for iteration in range(1, args.resamples + 1):
        indices = np.concatenate([
            rng.choice(group, len(group), replace=True) for group in strata
        ])
        pool = data.iloc[indices].reset_index(drop=True)
        lender, model = build_allocations(pool)
        rows.extend(share_rows(pool, lender, model, categories, iteration))
        if iteration % 1000 == 0:
            print(f"Completed {iteration:,}/{args.resamples:,}", flush=True)

    draws = pd.DataFrame(rows)
    draws.to_csv("kiva_100k_category_bootstrap_resamples.csv", index=False)

    summary = []
    for (dimension, category), group in draws.groupby(["dimension", "category"], sort=False):
        difference = group["difference_percentage_points"].to_numpy()
        ordinary_low, ordinary_high = np.quantile(difference, [0.025, 0.975])
        number_in_family = len(categories[dimension])
        tail = 0.05 / (2.0 * number_in_family)
        simultaneous_low, simultaneous_high = np.quantile(
            difference, [tail, 1.0 - tail]
        )
        point = original.loc[
            original["dimension"].eq(dimension)
            & original["category"].eq(category)
        ].iloc[0]
        summary.append({
            "dimension": dimension,
            "category": category,
            "candidate_loans": candidate_counts[(dimension, category)],
            "lender_original_capital": BUDGET * point["lender_capital_share_pct"] / 100.0,
            "model_original_capital": BUDGET * point["model_capital_share_pct"] / 100.0,
            "lender_original_capital_share_pct": point["lender_capital_share_pct"],
            "model_original_capital_share_pct": point["model_capital_share_pct"],
            "difference_original_percentage_points": point["difference_percentage_points"],
            "bootstrap_mean_difference_percentage_points": float(difference.mean()),
            "ordinary_ci_95_low": ordinary_low,
            "ordinary_ci_95_high": ordinary_high,
            "ordinary_ci_excludes_zero": bool(ordinary_low > 0 or ordinary_high < 0),
            "familywise_bonferroni_ci_95_low": simultaneous_low,
            "familywise_bonferroni_ci_95_high": simultaneous_high,
            "familywise_ci_excludes_zero": bool(
                simultaneous_low > 0 or simultaneous_high < 0
            ),
            "resamples_model_allocates_more_pct": float(100.0 * np.mean(difference > 0)),
            "resamples_equal_pct": float(100.0 * np.mean(difference == 0)),
        })
    summary = pd.DataFrame(summary).sort_values(
        ["dimension", "difference_original_percentage_points"],
        ascending=[True, False],
    )
    summary.to_csv("kiva_100k_category_bootstrap_summary.csv", index=False)

    print("\nORIGINAL AND BOOTSTRAPPED CATEGORY DIFFERENCES")
    for dimension in dimensions:
        print(f"\n{dimension.upper()}")
        columns = [
            "category", "candidate_loans", "lender_original_capital",
            "model_original_capital", "difference_original_percentage_points",
            "ordinary_ci_95_low", "ordinary_ci_95_high",
            "familywise_bonferroni_ci_95_low", "familywise_bonferroni_ci_95_high",
        ]
        print(summary.loc[summary["dimension"].eq(dimension), columns].to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        ))
    print("\nDifferences are model minus lender percentage points of the $100,000 budget.")
    print("For this budget, one percentage point equals $1,000.")
    print("Ordinary intervals are category-specific; familywise intervals apply a conservative")
    print("Bonferroni adjustment within each dimension to address multiple comparisons.")
    print("Poverty results include an unknown group because SPID poverty is missing for some loans.")
    print("Saved: kiva_100k_category_bootstrap_summary.csv")
    print("Saved: kiva_100k_category_bootstrap_resamples.csv")


if __name__ == "__main__":
    main()
