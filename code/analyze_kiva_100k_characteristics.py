"""Compare characteristics of the $100k lender and 50/50 model portfolios.

Input: kiva_100k_loan_allocations.csv

The original portfolios use the exact same pooled allocation rules as the main
study. Bootstrap resamples contain 100 draws with replacement from each Q3
month. Percentiles, rankings and both $100,000 allocations are rebuilt within
every resample. This script makes no AI calls and does not retrain any model.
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
        raise ValueError("The resampled candidate pool cannot absorb $100,000.")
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
    composite = (impact + repayment) / 2.0
    ids = pool["loan_id"].to_numpy()
    position = np.arange(len(pool))

    # Last key is primary. Position resolves ties between repeated bootstrap draws.
    model_order = np.lexsort(
        (position, ids, -repayment, -impact, -composite)
    )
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


def weighted_known(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(values) & (weights > TOLERANCE)
    known_capital = weights[valid].sum()
    if known_capital <= TOLERANCE:
        return np.nan, 0.0
    return (
        float(np.average(values[valid], weights=weights[valid])),
        float(100.0 * known_capital / weights.sum()),
    )


def concentration(codes: np.ndarray, weights: np.ndarray) -> tuple[float, float, float, int]:
    receives = weights > TOLERANCE
    totals = np.bincount(codes[receives], weights=weights[receives])
    totals = totals[totals > TOLERANCE]
    shares = totals / totals.sum()
    hhi = float(np.square(shares).sum())
    top_five = float(100.0 * np.sort(shares)[-5:].sum())
    return hhi, 1.0 / hhi, top_five, int(len(totals))


def portfolio_metrics(pool: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
    loan_amount, _ = weighted_known(pool["loan_amount"].to_numpy(), weights)
    vulnerability, _ = weighted_known(pool["vulnerability_score"].to_numpy(), weights)
    female, gender_coverage = weighted_known(
        100.0 * pool["female_percent"].to_numpy(), weights
    )
    term, term_coverage = weighted_known(pool["repayment_term"].to_numpy(), weights)
    borrowers, borrower_coverage = weighted_known(pool["borrower_count"].to_numpy(), weights)

    gender_known = np.isfinite(pool["female_percent"].to_numpy())
    known_gender_capital = weights[gender_known].sum()
    all_female_share = (
        100.0 * weights[gender_known & pool["female_percent"].eq(1).to_numpy()].sum()
        / known_gender_capital if known_gender_capital else np.nan
    )
    borrower_known = np.isfinite(pool["borrower_count"].to_numpy())
    known_borrower_capital = weights[borrower_known].sum()
    single_share = (
        100.0 * weights[borrower_known & pool["borrower_count"].eq(1).to_numpy()].sum()
        / known_borrower_capital if known_borrower_capital else np.nan
    )

    country_codes = pd.factorize(pool["country"], sort=True)[0]
    sector_codes = pd.factorize(pool["sector"], sort=True)[0]
    country_hhi, country_effective, country_top5, countries = concentration(
        country_codes, weights
    )
    sector_hhi, sector_effective, sector_top5, sectors = concentration(
        sector_codes, weights
    )
    requested = pool["loan_amount"].to_numpy()
    receives = weights > TOLERANCE

    return {
        "loans_receiving_capital": float(receives.sum()),
        "fully_funded_loans": float((weights >= requested - TOLERANCE).sum()),
        "capital_weighted_loan_amount": loan_amount,
        "capital_weighted_vulnerability_score": vulnerability,
        "capital_weighted_female_percent_known": female,
        "all_female_capital_share_among_known_pct": all_female_share,
        "gender_data_capital_coverage_pct": gender_coverage,
        "capital_weighted_borrower_count_known": borrowers,
        "single_borrower_capital_share_among_known_pct": single_share,
        "borrower_data_capital_coverage_pct": borrower_coverage,
        "capital_weighted_repayment_term_known": term,
        "repayment_term_capital_coverage_pct": term_coverage,
        "country_capital_hhi": country_hhi,
        "effective_number_of_countries": country_effective,
        "top5_country_capital_share_pct": country_top5,
        "countries_receiving_capital": float(countries),
        "sector_capital_hhi": sector_hhi,
        "effective_number_of_sectors": sector_effective,
        "top5_sector_capital_share_pct": sector_top5,
        "sectors_receiving_capital": float(sectors),
    }


def category_table(
    data: pd.DataFrame,
    lender: np.ndarray,
    model: np.ndarray,
) -> pd.DataFrame:
    frames = []
    dimensions = ["cohort", "country", "sector", "activity", "gender_group"]
    for dimension in dimensions:
        rows = []
        for category, index in data.groupby(dimension, dropna=False).groups.items():
            positions = np.asarray(list(index), dtype=int)
            lender_capital = float(lender[positions].sum())
            model_capital = float(model[positions].sum())
            rows.append({
                "dimension": dimension,
                "category": str(category),
                "candidate_loans": len(positions),
                "candidate_requested_capital": float(data.loc[positions, "loan_amount"].sum()),
                "lender_loans_receiving_capital": int((lender[positions] > TOLERANCE).sum()),
                "lender_capital": lender_capital,
                "lender_capital_share_pct": 100.0 * lender_capital / BUDGET,
                "model_loans_receiving_capital": int((model[positions] > TOLERANCE).sum()),
                "model_capital": model_capital,
                "model_capital_share_pct": 100.0 * model_capital / BUDGET,
                "model_minus_lender_capital": model_capital - lender_capital,
                "model_minus_lender_share_percentage_points":
                    100.0 * (model_capital - lender_capital) / BUDGET,
            })
        frame = pd.DataFrame(rows).sort_values(
            ["model_capital", "lender_capital", "category"],
            ascending=[False, False, True],
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("kiva_100k_loan_allocations.csv"))
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = pd.read_csv(args.input, low_memory=False)
    required = [
        "loan_id", "cohort", "loan_amount", "raw_final_impact_score",
        "predicted_repayment_probability", "funding_velocity_dollars_per_hour",
        "historical_funding_percentage", "lender_count", "country", "sector",
        "activity", "vulnerability_score", "female_percent", "borrower_count",
        "repayment_term",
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
        "female_percent", "borrower_count", "repayment_term",
    ]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    complete = [column for column in numeric if column not in {
        "female_percent", "borrower_count", "repayment_term"
    }]
    if not np.isfinite(data[complete].to_numpy()).all():
        raise ValueError("A required complete numeric field is missing or non-finite.")
    expected = {"2013-07": 100, "2013-08": 100, "2013-09": 100}
    if data["cohort"].value_counts(dropna=False).to_dict() != expected:
        raise ValueError("Expected 100 loans in each Q3 2013 month.")

    gender = np.full(len(data), "unknown", dtype=object)
    known_gender = data["female_percent"].notna().to_numpy()
    if not data.loc[known_gender, "female_percent"].between(0, 1).all():
        raise ValueError("female_percent must use the 0-to-1 scale.")
    gender[known_gender & data["female_percent"].eq(1).to_numpy()] = "all_female"
    gender[known_gender & data["female_percent"].eq(0).to_numpy()] = "all_male"
    gender[known_gender & data["female_percent"].between(0, 1, inclusive="neither").to_numpy()] = "mixed_gender"
    data["gender_group"] = gender

    lender, model = build_allocations(data)
    lender_metrics = portfolio_metrics(data, lender)
    model_metrics = portfolio_metrics(data, model)
    metric_names = list(lender_metrics)

    categories = category_table(data, lender, model)
    categories.to_csv("kiva_100k_characteristics_by_category.csv", index=False)

    overlap = pd.DataFrame([{
        "lender_loans_receiving_capital": int((lender > TOLERANCE).sum()),
        "model_loans_receiving_capital": int((model > TOLERANCE).sum()),
        "loans_receiving_capital_from_both": int(
            ((lender > TOLERANCE) & (model > TOLERANCE)).sum()
        ),
        "capital_allocation_overlap": float(np.minimum(lender, model).sum()),
        "capital_allocation_overlap_pct_of_budget": float(
            100.0 * np.minimum(lender, model).sum() / BUDGET
        ),
    }])
    overlap.to_csv("kiva_100k_portfolio_overlap.csv", index=False)

    strata = [
        np.flatnonzero(data["cohort"].eq(month).to_numpy()) for month in expected
    ]
    rng = np.random.default_rng(args.seed)
    draws = []
    print(f"Running {args.resamples:,} paired characteristic resamples...", flush=True)
    for iteration in range(args.resamples):
        indices = np.concatenate([
            rng.choice(group, len(group), replace=True) for group in strata
        ])
        pool = data.iloc[indices].reset_index(drop=True)
        lender_draw, model_draw = build_allocations(pool)
        lender_result = portfolio_metrics(pool, lender_draw)
        model_result = portfolio_metrics(pool, model_draw)
        row = {"resample": iteration + 1}
        for metric in metric_names:
            row[f"lender_{metric}"] = lender_result[metric]
            row[f"model_{metric}"] = model_result[metric]
            row[f"difference_{metric}"] = model_result[metric] - lender_result[metric]
        draws.append(row)
        if (iteration + 1) % 1000 == 0:
            print(f"Completed {iteration + 1:,}/{args.resamples:,}", flush=True)

    draws = pd.DataFrame(draws)
    draws.to_csv("kiva_100k_characteristics_bootstrap_resamples.csv", index=False)
    summary_rows = []
    for metric in metric_names:
        difference = draws[f"difference_{metric}"]
        low, high = np.nanquantile(difference, [0.025, 0.975])
        summary_rows.append({
            "metric": metric,
            "lender_original": lender_metrics[metric],
            "model_original": model_metrics[metric],
            "difference_original_model_minus_lender":
                model_metrics[metric] - lender_metrics[metric],
            "bootstrap_mean_difference": float(difference.mean()),
            "difference_ci_95_low": float(low),
            "difference_ci_95_high": float(high),
            "ci_excludes_zero": bool(low > 0 or high < 0),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv("kiva_100k_characteristics_summary.csv", index=False)

    print("\nPORTFOLIO CHARACTERISTICS: MODEL MINUS LENDER")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nPORTFOLIO OVERLAP")
    print(overlap.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nSaved:")
    print("kiva_100k_characteristics_summary.csv")
    print("kiva_100k_characteristics_by_category.csv")
    print("kiva_100k_portfolio_overlap.csv")
    print("kiva_100k_characteristics_bootstrap_resamples.csv")
    print("\nGender, borrower-count and repayment-term means use known values only.")
    print("Their separate coverage metrics show how much allocated capital had known data.")
    print("Characteristic differences are descriptive; no direction is automatically better.")


if __name__ == "__main__":
    main()
