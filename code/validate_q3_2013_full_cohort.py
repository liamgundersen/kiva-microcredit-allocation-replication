import joblib
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


DATA_FILE = "kiva_model_v4_climate.csv"
MODEL_FILE = "xgboost_research_pre_q3_2013_calibrated.joblib"
OUTPUT_FILE = "q3_2013_full_cohort_risk_validation.csv"

BOOLEAN_FEATURES = [
    "all_female",
    "all_male",
    "mixed_gender",
]


def report_metrics(name, group):
    y_true = group["target_default"].astype(int)
    y_prob = group["predicted_default_probability"]

    actual_rate = y_true.mean()
    baseline_brier = actual_rate * (1 - actual_rate)

    print(f"\n{name}")
    print("=" * 60)
    print(f"Loans: {len(group):,}")
    print(f"Defaults: {int(y_true.sum()):,}")
    print(f"Actual default rate: {actual_rate:.4%}")
    print(f"Mean predicted risk: {y_prob.mean():.4%}")

    print(
        "Mean prediction for defaults: "
        f"{y_prob.loc[y_true.eq(1)].mean():.4%}"
    )

    print(
        "Mean prediction for paid loans: "
        f"{y_prob.loc[y_true.eq(0)].mean():.4%}"
    )

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(y_true, y_prob):.4f}"
    )

    print(
        f"PR-AUC: "
        f"{average_precision_score(y_true, y_prob):.4f}"
    )

    print(
        f"Brier score: "
        f"{brier_score_loss(y_true, y_prob):.6f}"
    )

    print(
        f"Constant baseline Brier: "
        f"{baseline_brier:.6f}"
    )


print("Loading model and enriched data...")

model = joblib.load(MODEL_FILE)

df = pd.read_csv(
    DATA_FILE,
    low_memory=False,
)

if hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
else:
    fitted_estimator = (
        model.calibrated_classifiers_[0].estimator
    )
    features = list(
        fitted_estimator.feature_names_in_
    )

print(f"Recovered {len(features)} model features.")

df["posted_year"] = pd.to_numeric(
    df["posted_year"],
    errors="coerce",
)

df["posted_month"] = pd.to_numeric(
    df["posted_month"],
    errors="coerce",
)

df["target_default"] = pd.to_numeric(
    df["target_default"],
    errors="coerce",
)

for column in BOOLEAN_FEATURES:
    df[column] = (
        pd.to_numeric(
            df[column],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

q3 = df.loc[
    df["posted_year"].eq(2013)
    & df["posted_month"].isin([7, 8, 9])
    & df["target_default"].isin([0, 1])
].copy()

q3["target_default"] = (
    q3["target_default"].astype(int)
)

print(f"Scoring {len(q3):,} Q3 2013 loans...")

q3["predicted_default_probability"] = (
    model.predict_proba(
        q3[features]
    )[:, 1]
)

q3["predicted_repayment_probability"] = (
    1 - q3["predicted_default_probability"]
)

report_metrics(
    "COMPLETE Q3 2013",
    q3,
)

for month in [7, 8, 9]:
    monthly = q3.loc[
        q3["posted_month"].eq(month)
    ]

    report_metrics(
        f"2013-{month:02d}",
        monthly,
    )

q3.to_csv(
    OUTPUT_FILE,
    index=False,
)

print(f"\nSaved: {OUTPUT_FILE}")