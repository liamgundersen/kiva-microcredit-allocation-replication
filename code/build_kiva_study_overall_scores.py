"""Create the primary 50/50 impact-repayment score for the Q3 2013 study.

Inputs
------
kiva_study_impact_2013_q3.csv
kiva_study_sample_300_2013_q3_with_risk.csv

Output
------
kiva_study_300_overall_scores.csv

The score is calculated across the complete 300-loan candidate pool:
    50% impact percentile + 50% repayment percentile

Impact uses the weighted raw impact score, not the display rescaling.
"""

from pathlib import Path

import pandas as pd


IMPACT_FILE = Path("kiva_study_impact_2013_q3.csv")
RISK_FILE = Path("kiva_study_sample_300_2013_q3_with_risk.csv")
OUTPUT_FILE = Path("kiva_study_300_overall_scores.csv")

IMPACT_WEIGHT = 0.50
REPAYMENT_WEIGHT = 0.50


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    file_name: str,
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{file_name} is missing columns: {missing}")


def choose_impact_column(frame: pd.DataFrame) -> str:
    candidates = [
        "raw_final_impact_score",
        "raw_final_score",
    ]
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(
        f"{IMPACT_FILE} contains neither raw_final_impact_score "
        "nor raw_final_score."
    )


def choose_cohort_column(frame: pd.DataFrame) -> str:
    for column in ["cohort", "posted_cohort"]:
        if column in frame.columns:
            return column

    if {"posted_year", "posted_month"}.issubset(frame.columns):
        year = pd.to_numeric(frame["posted_year"], errors="coerce")
        month = pd.to_numeric(frame["posted_month"], errors="coerce")
        if year.isna().any() or month.isna().any():
            raise ValueError("Some posted_year or posted_month values are missing.")
        frame["cohort"] = (
            year.astype(int).astype(str)
            + "-"
            + month.astype(int).astype(str).str.zfill(2)
        )
        return "cohort"

    raise ValueError(
        "The risk file needs cohort, posted_cohort, or posted_year/posted_month."
    )


def main() -> None:
    require_file(IMPACT_FILE)
    require_file(RISK_FILE)

    print("Loading completed impact and risk results...")
    impact = pd.read_csv(IMPACT_FILE, low_memory=False)
    risk = pd.read_csv(RISK_FILE, low_memory=False)

    require_columns(impact, ["loan_id"], IMPACT_FILE.name)
    require_columns(risk, ["loan_id"], RISK_FILE.name)

    impact["loan_id"] = pd.to_numeric(impact["loan_id"], errors="coerce")
    risk["loan_id"] = pd.to_numeric(risk["loan_id"], errors="coerce")

    if impact["loan_id"].isna().any() or risk["loan_id"].isna().any():
        raise ValueError("At least one loan_id could not be read as a number.")
    if impact["loan_id"].duplicated().any():
        raise ValueError("The impact file contains duplicate loan IDs.")
    if risk["loan_id"].duplicated().any():
        raise ValueError("The risk file contains duplicate loan IDs.")

    impact_column = choose_impact_column(impact)
    cohort_column = choose_cohort_column(risk)

    if "predicted_repayment_probability" not in risk.columns:
        require_columns(
            risk,
            ["predicted_default_probability"],
            RISK_FILE.name,
        )
        risk["predicted_repayment_probability"] = (
            1.0
            - pd.to_numeric(
                risk["predicted_default_probability"],
                errors="coerce",
            )
        )

    impact_fields = [
        "loan_id",
        impact_column,
        "immediate_score",
        "future_score",
        "community_score",
        "vulnerability_score",
        "spid_poverty_rate",
        "spid_poverty_data_year",
        "spid_lookup_method",
        "spid_region",
        "description_excluded_from_scoring",
        "all_components_complete",
    ]
    impact_fields = [
        column for column in impact_fields if column in impact.columns
    ]

    # The risk file is the base dataset. Add only research impact outputs so
    # historical status, funding, and risk fields remain single authoritative
    # columns rather than receiving merge suffixes.
    data = risk.merge(
        impact[impact_fields],
        on="loan_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = data.loc[data["_merge"] != "both", "loan_id"].tolist()
    if unmatched:
        raise ValueError(
            f"Missing impact results for {len(unmatched)} loans. "
            f"First IDs: {unmatched[:10]}"
        )
    data = data.drop(columns="_merge")

    if impact_column != "raw_final_impact_score":
        data = data.rename(columns={impact_column: "raw_final_impact_score"})

    data["raw_final_impact_score"] = pd.to_numeric(
        data["raw_final_impact_score"], errors="coerce"
    )
    data["predicted_repayment_probability"] = pd.to_numeric(
        data["predicted_repayment_probability"], errors="coerce"
    )

    if data["raw_final_impact_score"].isna().any():
        raise ValueError("At least one loan is missing a raw impact score.")
    if data["predicted_repayment_probability"].isna().any():
        raise ValueError("At least one loan is missing repayment probability.")
    if not data["predicted_repayment_probability"].between(0, 1).all():
        raise ValueError("Repayment probabilities must be between 0 and 1.")

    if cohort_column != "cohort":
        data["cohort"] = data[cohort_column].astype(str)
    else:
        data["cohort"] = data["cohort"].astype(str)

    cohort_sizes = data.groupby("cohort")["loan_id"].size()
    if len(data) != 300:
        raise ValueError(f"Expected 300 loans but found {len(data)}.")
    if len(cohort_sizes) != 3 or not cohort_sizes.eq(100).all():
        raise ValueError(
            "Expected three cohorts of 100 loans. Found: "
            + cohort_sizes.to_dict().__repr__()
        )

    # Rank all 300 loans as one candidate pool. Average ranks preserve genuine
    # ties rather than inventing differences.
    data["impact_percentile"] = (
        data["raw_final_impact_score"]
        .rank(method="average", pct=True)
        .mul(100.0)
    )
    data["repayment_percentile"] = (
        data["predicted_repayment_probability"]
        .rank(method="average", pct=True)
        .mul(100.0)
    )

    data["overall_score"] = (
        IMPACT_WEIGHT * data["impact_percentile"]
        + REPAYMENT_WEIGHT * data["repayment_percentile"]
    )

    ordered = data.sort_values(
        by=[
            "overall_score",
            "impact_percentile",
            "repayment_percentile",
            "loan_id",
        ],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    data["overall_rank"] = 0
    data.loc[ordered.index, "overall_rank"] = range(1, len(ordered) + 1)
    data["overall_rank"] = data["overall_rank"].astype(int)

    for column in [
        "impact_percentile",
        "repayment_percentile",
        "overall_score",
    ]:
        data[column] = data[column].round(4)

    priority_columns = [
        "loan_id",
        "cohort",
        "raw_final_impact_score",
        "predicted_repayment_probability",
        "impact_percentile",
        "repayment_percentile",
        "overall_score",
        "overall_rank",
    ]
    remaining_columns = [
        column for column in data.columns if column not in priority_columns
    ]
    data = data[priority_columns + remaining_columns]

    data.to_csv(OUTPUT_FILE, index=False)

    print("\nCOHORT CHECK")
    print(cohort_sizes.to_string())

    print("\nSCORE SUMMARY")
    print(
        data[[
            "raw_final_impact_score",
            "predicted_repayment_probability",
            "impact_percentile",
            "repayment_percentile",
            "overall_score",
        ]]
        .describe()
        .round(4)
        .to_string()
    )

    print("\nTOP 15 LOANS ACROSS THE COMPLETE CANDIDATE POOL")
    display_columns = [
        "cohort",
        "overall_rank",
        "loan_id",
        "loan_name" if "loan_name" in data.columns else "loan_id",
        "impact_percentile",
        "repayment_percentile",
        "overall_score",
    ]
    print(
        data.loc[data["overall_rank"] <= 15]
        .sort_values("overall_rank")
        [display_columns]
        .to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"Rows: {len(data)}")


if __name__ == "__main__":
    main()
