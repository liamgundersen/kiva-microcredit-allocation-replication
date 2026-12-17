import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


DATA_FILE = "kiva_model_v4_climate.csv"
STUDY_FILE = "kiva_study_sample_300_2013_q3.csv"
OUTPUT_FILE = "kiva_study_sample_300_2013_q3_with_risk.csv"
MODEL_FILE = "xgboost_research_pre_q3_2013_calibrated.joblib"

BASE_TRAIN_END = (2012, 12)
CALIBRATION_START = (2013, 1)
CALIBRATION_END = (2013, 6)

LOAN_FEATURES = [
    "loan_amount", "repayment_term", "scheduled_num_payments",
    "avg_money_per_scheduled_payment", "loan_use_chars", "loan_use_words",
    "posted_month", "posted_weekday",
]

COUNTRY_FEATURES = [
    "agriculture_value_added_pct_gdp", "domestic_credit_private_sector",
    "gdp_growth", "gdp_per_capita", "inflation", "population_total",
    "rural_population_pct", "unemployment", "control_of_corruption",
    "government_effectiveness", "rule_of_law",
]

BORROWER_FEATURES = ["borrower_count", "female_percent", "male_percent"]

LOCATION_CLIMATE_FEATURES = [
    "latitude", "longitude", "climate_pdsi", "climate_tmax", "climate_soil",
]

PARTNER_FEATURES = [
    "partner_matured_unpaid_rate", "partner_smoothed_unpaid_rate",
    "partner_avg_loan_amount_matured",
    "partner_avg_repayment_term_matured",
    "partner_avg_days_to_fund_matured",
    "partner_avg_borrower_count_matured", "partner_days_active",
]

NUMERIC_FEATURES = (
    LOAN_FEATURES + COUNTRY_FEATURES + BORROWER_FEATURES
    + LOCATION_CLIMATE_FEATURES + PARTNER_FEATURES
)
CATEGORICAL_FEATURES = ["activity", "sector", "repayment_interval"]
BOOLEAN_FEATURES = ["all_female", "all_male", "mixed_gender"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES


def month_index(year, month):
    return year.astype(int) * 12 + month.astype(int)


def first_nonmissing_by_group(frame, group_columns, value_columns):
    """Build a lookup without averaging country-year indicators."""
    available = [column for column in value_columns if column in frame.columns]
    return (
        frame.dropna(subset=group_columns)
        .groupby(group_columns, as_index=False)[available]
        .first()
    )


def enrich_unmatched_study_rows(study_rows, enriched_data):
    """Reconstruct features for expired loans absent from the labeled model file.

    Raw loan, borrower, and categorical fields come from the study file itself.
    Country indicators come from the same country/year. Climate comes from the
    nearest observed coordinate. Partner histories come from the most recent
    earlier loan for that partner, preventing future leakage.
    """
    rebuilt = study_rows.copy()

    # Numeric/boolean raw fields already present in the original master export.
    raw_features = (
        LOAN_FEATURES + BORROWER_FEATURES + BOOLEAN_FEATURES
        + ["latitude", "longitude"]
    )
    for column in raw_features + CATEGORICAL_FEATURES:
        if column not in rebuilt.columns:
            rebuilt[column] = np.nan

    # Country economics and governance: values are country-year measures.
    country_keys = ["country", "posted_year"]
    if all(column in enriched_data.columns for column in country_keys):
        country_lookup = first_nonmissing_by_group(
            enriched_data, country_keys, COUNTRY_FEATURES
        )
        rebuilt = rebuilt.merge(
            country_lookup,
            on=country_keys,
            how="left",
            suffixes=("", "_country_lookup"),
        )
        for column in COUNTRY_FEATURES:
            lookup_column = column + "_country_lookup"
            if lookup_column in rebuilt.columns:
                if column not in rebuilt.columns:
                    rebuilt[column] = rebuilt[lookup_column]
                else:
                    rebuilt[column] = rebuilt[column].fillna(rebuilt[lookup_column])
                rebuilt = rebuilt.drop(columns=lookup_column)

    # Climate: use exact coordinates when possible, otherwise nearest neighbor.
    climate_columns = ["climate_pdsi", "climate_tmax", "climate_soil"]
    climate_donors = enriched_data.dropna(subset=["latitude", "longitude"]).copy()
    climate_donors = climate_donors.dropna(subset=climate_columns, how="all")
    if not climate_donors.empty:
        from sklearn.neighbors import NearestNeighbors

        donor_coordinates = climate_donors[["latitude", "longitude"]].astype(float)
        neighbor_model = NearestNeighbors(n_neighbors=1, metric="haversine")
        neighbor_model.fit(np.radians(donor_coordinates.to_numpy()))

        valid_coordinates = rebuilt["latitude"].notna() & rebuilt["longitude"].notna()
        if valid_coordinates.any():
            query_coordinates = rebuilt.loc[
                valid_coordinates, ["latitude", "longitude"]
            ].astype(float)
            _, neighbor_indices = neighbor_model.kneighbors(
                np.radians(query_coordinates.to_numpy())
            )
            donor_values = climate_donors.iloc[neighbor_indices[:, 0]]
            for column in climate_columns:
                rebuilt.loc[valid_coordinates, column] = donor_values[column].to_numpy()

    # Historical partner measures: most recent strictly earlier loan per partner.
    if "partner_id" in rebuilt.columns and "partner_id" in enriched_data.columns:
        donor = enriched_data.copy()
        donor["posted_date_parsed"] = pd.to_datetime(
            donor.get("posted_date"), errors="coerce", utc=True
        )
        rebuilt["posted_date_parsed"] = pd.to_datetime(
            rebuilt.get("posted_date"), errors="coerce", utc=True
        )
        donor["partner_id"] = pd.to_numeric(donor["partner_id"], errors="coerce")
        rebuilt["partner_id"] = pd.to_numeric(rebuilt["partner_id"], errors="coerce")

        for index, row in rebuilt.iterrows():
            candidates = donor.loc[
                donor["partner_id"].eq(row["partner_id"])
                & donor["posted_date_parsed"].lt(row["posted_date_parsed"])
            ]
            if candidates.empty:
                continue
            latest = candidates.sort_values("posted_date_parsed").iloc[-1]
            for column in PARTNER_FEATURES:
                rebuilt.at[index, column] = latest[column]

        rebuilt = rebuilt.drop(columns="posted_date_parsed")

    for feature in FEATURES:
        if feature not in rebuilt.columns:
            rebuilt[feature] = np.nan
    return rebuilt[["loan_id"] + FEATURES]


print("Loading enriched modeling data...")
df = pd.read_csv(DATA_FILE, low_memory=False)
study = pd.read_csv(STUDY_FILE, low_memory=False)

required_model_columns = set(FEATURES + [
    "loan_id", "posted_year", "posted_month", "posted_date", "target_default",
    "country", "partner_id",
])
missing = sorted(required_model_columns - set(df.columns))
if missing:
    raise ValueError("Missing modeling columns:\n" + "\n".join(missing))

if "loan_id" not in study.columns:
    raise ValueError("Study file does not contain loan_id.")

required_study_columns = {
    "loan_id", "posted_year", "posted_month", "posted_date", "country",
    "partner_id", "latitude", "longitude",
} | set(LOAN_FEATURES + BORROWER_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES)
missing_study_columns = sorted(required_study_columns - set(study.columns))
if missing_study_columns:
    raise ValueError("Missing study columns:\n" + "\n".join(missing_study_columns))

for frame in (df, study):
    frame["loan_id"] = pd.to_numeric(frame["loan_id"], errors="coerce")

df["posted_year"] = pd.to_numeric(df["posted_year"], errors="coerce")
df["posted_month"] = pd.to_numeric(df["posted_month"], errors="coerce")
df["target_default"] = pd.to_numeric(df["target_default"], errors="coerce")

for column in BOOLEAN_FEATURES:
    df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)

dated = df["posted_year"].notna() & df["posted_month"].notna()
labeled = df["target_default"].isin([0, 1])
modeling = df.loc[dated & labeled].copy()
modeling["target_default"] = modeling["target_default"].astype(int)
modeling["month_index"] = month_index(
    modeling["posted_year"], modeling["posted_month"]
)

base_end = BASE_TRAIN_END[0] * 12 + BASE_TRAIN_END[1]
cal_start = CALIBRATION_START[0] * 12 + CALIBRATION_START[1]
cal_end = CALIBRATION_END[0] * 12 + CALIBRATION_END[1]

base = modeling.loc[modeling["month_index"] <= base_end].copy()
calibration = modeling.loc[
    modeling["month_index"].between(cal_start, cal_end)
].copy()

if base.empty or calibration.empty:
    raise ValueError("The chronological training/calibration split is empty.")
if base["target_default"].nunique() != 2:
    raise ValueError("Base training data must contain paid and defaulted loans.")
if calibration["target_default"].nunique() != 2:
    raise ValueError("Calibration data must contain paid and defaulted loans.")

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, NUMERIC_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES + BOOLEAN_FEATURES),
])

y_base = base["target_default"]
negative_count = int((y_base == 0).sum())
positive_count = int((y_base == 1).sum())

classifier = XGBClassifier(
    objective="binary:logistic", eval_metric="aucpr", n_estimators=500,
    learning_rate=0.05, max_depth=6, min_child_weight=5, gamma=0,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.0, reg_lambda=1.0,
    scale_pos_weight=negative_count / positive_count,
    tree_method="hist", random_state=42, n_jobs=-1,
)

base_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier),
])

print(f"Base training rows: {len(base):,}")
print(f"Base default rate: {y_base.mean():.4%}")
print(f"Calibration rows: {len(calibration):,}")
print(f"Calibration default rate: {calibration['target_default'].mean():.4%}")
print("Training base model...")
base_model.fit(base[FEATURES], y_base)

print("Calibrating probabilities...")
try:
    calibrated_model = CalibratedClassifierCV(
        estimator=base_model, method="sigmoid", cv="prefit"
    )
except TypeError:
    calibrated_model = CalibratedClassifierCV(
        base_estimator=base_model, method="sigmoid", cv="prefit"
    )
calibrated_model.fit(
    calibration[FEATURES], calibration["target_default"]
)

# Pull the enriched, time-correct feature row for every study loan.
# Duplicate IDs would make the join ambiguous, so fail rather than guess.
feature_rows = df.loc[df["loan_id"].isin(study["loan_id"]), ["loan_id"] + FEATURES].copy()
duplicate_ids = feature_rows.loc[feature_rows["loan_id"].duplicated(), "loan_id"].unique()
if len(duplicate_ids):
    raise ValueError(
        f"Enriched data contain duplicate rows for {len(duplicate_ids)} study loan IDs."
    )

scored = study.merge(feature_rows, on="loan_id", how="left", suffixes=("", "_enriched"), indicator=True)
missing_matches = scored.loc[scored["_merge"] != "both", "loan_id"].tolist()
scored = scored.drop(columns="_merge")

if missing_matches:
    print(
        f"Reconstructing complete enriched features for {len(missing_matches)} "
        "unmatched study loans..."
    )
    unmatched_study = study.loc[study["loan_id"].isin(missing_matches)].copy()
    reconstructed = enrich_unmatched_study_rows(unmatched_study, df)

    reconstructed_ids = set(reconstructed["loan_id"].dropna())
    still_missing = [loan_id for loan_id in missing_matches if loan_id not in reconstructed_ids]
    if still_missing:
        raise ValueError(
            f"Could not reconstruct {len(still_missing)} loans. First IDs: "
            f"{still_missing[:20]}"
        )

    unmatched_mask = scored["loan_id"].isin(missing_matches)
    replacement = scored.loc[unmatched_mask, study.columns].merge(
        reconstructed, on="loan_id", how="left", suffixes=("", "_reconstructed")
    )
    for feature in FEATURES:
        reconstructed_name = feature + "_reconstructed"
        if reconstructed_name in replacement.columns:
            replacement[feature] = replacement[reconstructed_name]
            replacement = replacement.drop(columns=reconstructed_name)
    scored = pd.concat([scored.loc[~unmatched_mask], replacement], ignore_index=True)

    missing_summary = scored.loc[
        scored["loan_id"].isin(missing_matches), FEATURES
    ].isna().sum()
    print("Remaining missing values among reconstructed loans:")
    print(missing_summary[missing_summary.gt(0)].to_string())

# If a feature existed in both files, use the enriched version consistently.
for feature in FEATURES:
    enriched_name = feature + "_enriched"
    if enriched_name in scored.columns:
        scored[feature] = scored[enriched_name]
        scored = scored.drop(columns=enriched_name)

for column in BOOLEAN_FEATURES:
    scored[column] = pd.to_numeric(scored[column], errors="coerce").fillna(0).astype(int)

print("Scoring 300 study loans...")
scored["predicted_default_probability"] = calibrated_model.predict_proba(
    scored[FEATURES]
)[:, 1]
scored["predicted_repayment_probability"] = 1.0 - scored["predicted_default_probability"]
scored["repayment_score_0_100"] = 100.0 * scored["predicted_repayment_probability"]

# Evaluate only funded loans with observed paid/defaulted outcomes.
if "actual_default" in scored.columns:
    actual = pd.to_numeric(scored["actual_default"], errors="coerce")
else:
    actual = pd.Series(np.nan, index=scored.index)
evaluation_mask = actual.isin([0, 1])

if evaluation_mask.sum() and actual.loc[evaluation_mask].nunique() == 2:
    y_true = actual.loc[evaluation_mask].astype(int)
    y_prob = scored.loc[evaluation_mask, "predicted_default_probability"]
    print("\nOUT-OF-SAMPLE STUDY PERFORMANCE (FUNDED LOANS ONLY)")
    print("Evaluated loans:", int(evaluation_mask.sum()))
    print("Actual defaults:", int(y_true.sum()))
    print("Actual default rate:", f"{y_true.mean():.4%}")
    print("ROC-AUC:", f"{roc_auc_score(y_true, y_prob):.4f}")
    print("PR-AUC:", f"{average_precision_score(y_true, y_prob):.4f}")
    print("Brier score:", f"{brier_score_loss(y_true, y_prob):.6f}")
else:
    print("Not enough observed outcome variation to calculate evaluation metrics.")

print("\nPREDICTED RISK BY HISTORICAL STATUS")
print(scored.groupby("status")["predicted_default_probability"].describe())

scored.to_csv(OUTPUT_FILE, index=False)
joblib.dump(calibrated_model, MODEL_FILE)
print(f"\nSaved scored study data: {OUTPUT_FILE}")
print(f"Saved research model: {MODEL_FILE}")