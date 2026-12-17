"""Run the pooled 300-loan Kiva study with a shared $100,000 budget.

Primary lender preference is measured by historical funding velocity:
    dollars historically funded / hours the listing was available

For fully funded loans, availability ends at the exact funded timestamp.
For expired loans, availability ends at the planned expiration timestamp.

The study pools July, August, and September 2013 because funding velocity is
expressed in the same dollars-per-hour unit throughout the stable Q3 period.

Input:
    kiva_study_300_overall_scores_repaired.csv

Outputs:
    kiva_100k_loan_allocations.csv
    kiva_100k_strategy_comparison.csv
    kiva_100k_random_simulations.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_FILE = Path("kiva_study_300_overall_scores_repaired.csv")
ALLOCATION_FILE = Path("kiva_100k_loan_allocations.csv")
COMPARISON_FILE = Path("kiva_100k_strategy_comparison.csv")
RANDOM_FILE = Path("kiva_100k_random_simulations.csv")

BUDGET = 100_000.0
RANDOM_SEED = 42
RANDOM_SIMULATIONS = 10_000
MONEY_TOLERANCE = 0.01

REQUIRED_COLUMNS = [
    "loan_id",
    "loan_amount",
    "funded_amount",
    "posted_date",
    "funded_date",
    "planned_expiration_date",
    "status",
    "lender_count",
    "overall_rank",
    "overall_score",
    "raw_final_impact_score",
    "impact_percentile",
    "predicted_repayment_probability",
    "repayment_percentile",
    "actual_default",
]


def allocate_in_order(
    requested: np.ndarray,
    order: np.ndarray,
    budget: float,
) -> np.ndarray:
    allocations = np.zeros(len(requested), dtype=float)
    remaining = float(budget)

    for index in order:
        if remaining <= MONEY_TOLERANCE:
            break
        amount = min(float(requested[index]), remaining)
        allocations[index] = amount
        remaining -= amount

    return allocations


def weighted_mean(values: pd.Series, weights: np.ndarray) -> float:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(numeric) & (weights > MONEY_TOLERANCE)
    if not valid.any():
        return np.nan
    return float(np.average(numeric[valid], weights=weights[valid]))


def summarize(
    data: pd.DataFrame,
    allocation: np.ndarray,
    strategy: str,
) -> dict[str, float | int | str]:
    requested = data["loan_amount"].to_numpy(dtype=float)
    receives = allocation > MONEY_TOLERANCE
    full = allocation >= requested - MONEY_TOLERANCE
    partial = receives & ~full

    actual_default = pd.to_numeric(
        data["actual_default"], errors="coerce"
    ).to_numpy(dtype=float)
    known = receives & np.isfinite(actual_default)
    defaulted = known & (actual_default == 1)
    expired = data["status"].astype(str).str.lower().eq("expired").to_numpy()

    known_capital = float(allocation[known].sum())
    default_capital = float(allocation[defaulted].sum())

    result: dict[str, float | int | str] = {
        "strategy": strategy,
        "total_capital": float(allocation.sum()),
        "loans_receiving_capital": int(receives.sum()),
        "fully_funded_loans": int(full.sum()),
        "partially_funded_loans": int(partial.sum()),
        "historically_defaulted_loans_funded": int(defaulted.sum()),
        "historically_expired_loans_funded": int((receives & expired).sum()),
        "capital_weighted_raw_impact": weighted_mean(
            data["raw_final_impact_score"], allocation
        ),
        "capital_weighted_impact_percentile": weighted_mean(
            data["impact_percentile"], allocation
        ),
        "capital_weighted_repayment_probability": weighted_mean(
            data["predicted_repayment_probability"], allocation
        ),
        "capital_weighted_repayment_percentile": weighted_mean(
            data["repayment_percentile"], allocation
        ),
        "capital_weighted_overall_score": weighted_mean(
            data["overall_score"], allocation
        ),
        "expected_repaid_capital": float(
            np.sum(
                allocation
                * data["predicted_repayment_probability"].to_numpy(dtype=float)
            )
        ),
        "capital_to_historical_defaults": default_capital,
        "historical_default_capital_rate_among_known_outcomes": (
            default_capital / known_capital if known_capital else np.nan
        ),
        "capital_to_historically_expired_loans": float(
            allocation[expired].sum()
        ),
        "capital_weighted_historical_funding_velocity": weighted_mean(
            data["funding_velocity_dollars_per_hour"], allocation
        ),
    }

    if "vulnerability_score" in data.columns:
        result["capital_weighted_vulnerability_score"] = weighted_mean(
            data["vulnerability_score"], allocation
        )

    return result


if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Required file not found: {INPUT_FILE}")

data = pd.read_csv(INPUT_FILE, low_memory=False)

missing_columns = [
    column for column in REQUIRED_COLUMNS if column not in data.columns
]
if missing_columns:
    raise ValueError(f"Input file is missing columns: {missing_columns}")
if len(data) != 300:
    raise ValueError(f"Expected 300 loans; found {len(data)}")
if data["loan_id"].duplicated().any():
    raise ValueError("Input contains duplicate loan IDs")

numeric_columns = [
    "loan_id",
    "loan_amount",
    "funded_amount",
    "lender_count",
    "overall_rank",
    "overall_score",
    "raw_final_impact_score",
    "impact_percentile",
    "predicted_repayment_probability",
    "repayment_percentile",
]
for column in numeric_columns:
    data[column] = pd.to_numeric(data[column], errors="coerce")

if data[numeric_columns].isna().any().any():
    counts = data[numeric_columns].isna().sum()
    raise ValueError(
        "Missing required numeric values:\n"
        + counts.loc[counts.gt(0)].to_string()
    )
if not data["loan_amount"].gt(0).all():
    raise ValueError("All loan amounts must be positive")
if not data["funded_amount"].ge(0).all():
    raise ValueError("Funded amounts cannot be negative")
if (data["funded_amount"] > data["loan_amount"] + MONEY_TOLERANCE).any():
    raise ValueError("At least one funded amount exceeds its request")

posted = pd.to_datetime(data["posted_date"], utc=True, errors="coerce")
funded = pd.to_datetime(data["funded_date"], utc=True, errors="coerce")
expiration = pd.to_datetime(
    data["planned_expiration_date"], utc=True, errors="coerce"
)

fully_funded_historically = (
    data["funded_amount"] >= data["loan_amount"] - MONEY_TOLERANCE
)
availability_end = expiration.copy()
availability_end.loc[fully_funded_historically] = funded.loc[
    fully_funded_historically
]

missing_time = posted.isna() | availability_end.isna()
if missing_time.any():
    ids = data.loc[missing_time, "loan_id"].astype(int).tolist()
    raise ValueError(
        f"Cannot calculate funding velocity for {len(ids)} loans. "
        f"First IDs: {ids[:10]}"
    )

availability_hours = (
    (availability_end - posted).dt.total_seconds() / 3600.0
)
if availability_hours.le(0).any():
    invalid = data.loc[availability_hours.le(0), "loan_id"].astype(int).tolist()
    raise ValueError(
        "Nonpositive listing duration found. "
        f"First IDs: {invalid[:10]}"
    )

data["historical_availability_hours"] = availability_hours
data["funding_velocity_dollars_per_hour"] = (
    data["funded_amount"] / availability_hours
)
data["historical_funding_percentage"] = (
    data["funded_amount"] / data["loan_amount"]
).clip(0, 1)

# Primary lender preference: dollars per hour. Funding percentage and lender
# count are only deterministic tie-breakers; they do not receive extra weight.
primary_lender_order = data.sort_values(
    [
        "funding_velocity_dollars_per_hour",
        "historical_funding_percentage",
        "lender_count",
        "loan_id",
    ],
    ascending=[False, False, False, True],
    kind="mergesort",
).index.to_numpy()

# Sensitivity test: every historically fully funded loan is forced ahead of
# every expired loan, then funding velocity determines order within each group.
data["historically_fully_funded_priority"] = (
    fully_funded_historically.astype(int)
)
expired_last_order = data.sort_values(
    [
        "historically_fully_funded_priority",
        "funding_velocity_dollars_per_hour",
        "historical_funding_percentage",
        "lender_count",
        "loan_id",
    ],
    ascending=[False, False, False, False, True],
    kind="mergesort",
).index.to_numpy()

orders = {
    "lender_preference_velocity": primary_lender_order,
    "lender_preference_expired_last": expired_last_order,
    "model_50_50": data.sort_values(
        ["overall_rank", "loan_id"],
        ascending=[True, True],
        kind="mergesort",
    ).index.to_numpy(),
    "model_impact_only": data.sort_values(
        ["impact_percentile", "loan_id"],
        ascending=[False, True],
        kind="mergesort",
    ).index.to_numpy(),
    "model_repayment_only": data.sort_values(
        ["predicted_repayment_probability", "loan_id"],
        ascending=[False, True],
        kind="mergesort",
    ).index.to_numpy(),
}

requested = data["loan_amount"].to_numpy(dtype=float)
allocations = {
    strategy: allocate_in_order(requested, order, BUDGET)
    for strategy, order in orders.items()
}

for strategy, allocation in allocations.items():
    if abs(allocation.sum() - BUDGET) > MONEY_TOLERANCE:
        raise AssertionError(f"{strategy} did not exhaust the budget")

rng = np.random.default_rng(RANDOM_SEED)
random_rows = []

print(f"Loans: {len(data)}")
print(f"Shared budget per strategy: ${BUDGET:,.2f}")
print(f"Running {RANDOM_SIMULATIONS:,} random allocations...")

for simulation in range(1, RANDOM_SIMULATIONS + 1):
    random_order = rng.permutation(len(data))
    random_allocation = allocate_in_order(requested, random_order, BUDGET)
    row = summarize(
        data,
        random_allocation,
        f"random_{simulation:05d}",
    )
    row["simulation"] = simulation
    random_rows.append(row)

random_results = pd.DataFrame(random_rows)
strategy_rows = [
    summarize(data, allocation, strategy)
    for strategy, allocation in allocations.items()
]

comparison_rows = list(strategy_rows)
random_metric_columns = [
    column
    for column in random_results.columns
    if column not in {"strategy", "simulation"}
]

for label, quantile in [
    ("random_p05", 0.05),
    ("random_median", 0.50),
    ("random_p95", 0.95),
]:
    row: dict[str, float | int | str] = {"strategy": label}
    for column in random_metric_columns:
        row[column] = float(random_results[column].quantile(quantile))
    comparison_rows.append(row)

comparison = pd.DataFrame(comparison_rows)

# Report each nonrandom strategy's percentile against the random benchmark for
# the principal outcomes. These are descriptive randomization benchmarks.
benchmark_metrics = [
    "capital_weighted_raw_impact",
    "capital_weighted_impact_percentile",
    "capital_weighted_repayment_probability",
    "capital_weighted_repayment_percentile",
    "capital_weighted_overall_score",
    "expected_repaid_capital",
]
if "capital_weighted_vulnerability_score" in random_results.columns:
    benchmark_metrics.append("capital_weighted_vulnerability_score")

for strategy_row in strategy_rows:
    percentile_row: dict[str, float | int | str] = {
        "strategy": f"{strategy_row['strategy']}_percentile_vs_random"
    }
    for column in benchmark_metrics:
        percentile_row[column] = float(
            100.0
            * (random_results[column] <= float(strategy_row[column])).mean()
        )
    comparison = pd.concat(
        [comparison, pd.DataFrame([percentile_row])],
        ignore_index=True,
    )

# Save primary and sensitivity preference ranks for auditing.
for rank_name, order in [
    ("lender_preference_velocity_rank", primary_lender_order),
    ("lender_preference_expired_last_rank", expired_last_order),
]:
    ranks = np.empty(len(data), dtype=int)
    ranks[order] = np.arange(1, len(data) + 1)
    data[rank_name] = ranks

for strategy, allocation in allocations.items():
    data[f"allocation_{strategy}"] = allocation.round(2)
    result_column = f"funding_result_{strategy}"
    data[result_column] = "not_funded"
    data.loc[allocation > MONEY_TOLERANCE, result_column] = "partially_funded"
    data.loc[
        allocation >= requested - MONEY_TOLERANCE,
        result_column,
    ] = "fully_funded"

data.to_csv(ALLOCATION_FILE, index=False)
comparison.to_csv(COMPARISON_FILE, index=False)
random_results.to_csv(RANDOM_FILE, index=False)

print("\nSTRATEGY COMPARISON")
print(
    comparison.loc[
        ~comparison["strategy"].str.endswith("_percentile_vs_random")
    ].round(6).to_string(index=False)
)

print("\nPERCENTILES VERSUS RANDOM")
print(
    comparison.loc[
        comparison["strategy"].str.endswith("_percentile_vs_random")
    ].round(4).to_string(index=False)
)

print("\nFUNDING RESULTS")
for strategy in orders:
    print(f"\n{strategy}")
    print(data[f"funding_result_{strategy}"].value_counts().to_string())

print("\nSAVED")
print(ALLOCATION_FILE)
print(COMPARISON_FILE)
print(RANDOM_FILE)
