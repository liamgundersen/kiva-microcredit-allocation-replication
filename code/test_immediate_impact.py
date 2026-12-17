from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from openai import OpenAI


MODEL = "gpt-5-nano"
INPUT_FILE = Path("impact_test_set_50.csv")
OUTPUT_FILE = Path("impact_test_results_primary_boosters.csv")

# Python uses zero-based indexing, so rows 36–38 are iloc[35:38].
START_INDEX = 19
END_INDEX = 25


# -------------------------------------------------------------------
# TWO-STAGE IMMEDIATE-IMPACT PROMPTS
# -------------------------------------------------------------------

# The first pass sees only activity and loan use. It asks for the description
# only when those fields cannot reliably distinguish the scoring categories.
FIRST_PASS_PROMPT = """
Classify the immediate borrower or household impact of a microfinance loan.
You receive only Activity and Loan use.

Return:
- one primary impact class;
- the smallest set of supported livelihood labels;
- the smallest set of supported household labels;
- a brief one-sentence reason;
- whether the full description is genuinely needed.

Request the description only when it could materially change the primary class
or labels, especially for:
- new business vs existing business;
- maintenance vs expansion vs protection;
- replacement vs added productive capacity;
- severity of health, safety, housing, water, sanitation, or education need;
- a possible direct household benefit not stated in the loan use.

Do not request it merely because more context would be interesting.

PRIMARY CLASSES
critical_health_or_survival: urgent intervention where severe deterioration,
serious injury, or loss of life is reasonably at stake.
health_safety_or_basic_need: direct important health, safety, food, water,
sanitation, housing, energy, or other essential household need.
education_access_or_continuity: directly pays a required education cost.
creates_new_livelihood: begins a new income-generating activity.
protects_existing_livelihood: preserves an existing livelihood facing a
credible interruption or meaningful decline.
expands_existing_livelihood: grows an existing livelihood's output, capacity,
customers, product range, margins, sales, or earning potential.
maintains_existing_livelihood: routine restocking, inputs, or maintenance that
keeps an existing activity operating at its current level.
meaningful_household_or_personal_improvement: substantial direct quality-of-life
improvement not covered by stronger essential-need classes.
minor_immediate_opportunity: real but limited, optional, incremental, or weakly
supported direct benefit.
no_clear_immediate_impact: no meaningful direct livelihood or household effect.

BOUNDARIES
- Choose the strongest direct borrower or household effect, not customer or
  community benefits.
- Business effects take priority over indirect family-welfare claims.
- Routine restocking is maintenance unless the text explicitly indicates added
  stock, variety, capacity, customers, or business size.
- Protection requires a credible threat to current operations or earnings.
- Do not infer profit-margin improvement from greater sales alone.
- Loan size, repayment history, and lender praise are irrelevant.
- Select only distinct mechanisms. Python handles scoring and overlap.
- Every label array must contain positive labels or its no-clear label.

The reason must be one short sentence. Do not calculate a score.
""".strip()


DESCRIPTION_PASS_PROMPT = """
Resolve an immediate-impact classification using Activity, Loan use, and the
full loan description.

Return one primary class, the smallest supported livelihood-label set, the
smallest supported household-label set, and one short reason.

Use the same class boundaries:
- new activity -> creates_new_livelihood;
- ordinary continuation/restocking -> maintains_existing_livelihood;
- explicit growth in capacity, output, variety, customers, or scale ->
  expands_existing_livelihood;
- credible risk of interruption or decline -> protects_existing_livelihood;
- direct urgent or essential household interventions use the relevant health,
  safety, basic-need, or education class.

Count only direct borrower or household effects. Do not count customers,
patients, students, or the broader community here. Ignore loan size, repayment
history, lender praise, and vague promises of helping the family.
Select only distinct mechanisms. Python handles scoring and overlap.
The reason must be one short sentence. Do not calculate a score.
""".strip()


# -------------------------------------------------------------------
# PRIMARY CLASSES
# -------------------------------------------------------------------

PRIMARY_CLASS_SCORES = {
    "critical_health_or_survival": 5.0,
    "health_safety_or_basic_need": 4.4,
    "protects_existing_livelihood": 4,
    "education_access_or_continuity": 3.25,
    "creates_new_livelihood": 3.5,
    "expands_existing_livelihood": 3,
    "meaningful_household_or_personal_improvement": 2.5,
    "maintains_existing_livelihood": 2.0,
    "minor_immediate_opportunity": 1,
    "no_clear_immediate_impact": 0.0,
}

MAX_SCORE = 5.0

# Every selected label that directly supports the primary class adds a small
# robustness increment. This rewards a primary classification supported by
# several concrete mechanisms without allowing label count to dominate.
SUPPORTING_LABEL_INCREMENT = 0.10
MAX_SUPPORTING_ROBUSTNESS_BOOST = 0.30


# -------------------------------------------------------------------
# DETAILED LABELS
# -------------------------------------------------------------------

LIVELIHOOD_LABELS = [
    "creates_new_income_source",
    "increases_production_capacity",
    "increases_profit_margin",
    "improves_product_quality_or_value",
    "expands_customer_access",
    "protects_existing_income",
    "maintains_normal_business_operations",
    "increases_sales_or_inventory_volume",
    "improves_income_stability",
    "no_clear_immediate_livelihood_benefit",
]

HOUSEHOLD_LABELS = [
    "improves_health",
    "prevents_health_deterioration",
    "improves_food_security",
    "improves_access_to_safe_water",
    "improves_sanitation",
    "improves_housing_safety",
    "supports_education",
    "improves_energy_access",
    "reduces_time_or_physical_burden",
    "improves_personal_safety",
    "meets_other_essential_household_need",
    "no_clear_immediate_personal_benefit",
]


# -------------------------------------------------------------------
# LABELS THAT SUPPORT EACH PRIMARY CLASS
# -------------------------------------------------------------------
#
# A selected label in the relevant set earns +0.10 as evidence that the
# primary class is robustly supported. It does not receive its larger
# distinct-impact booster because that effect is already represented in the
# primary base score.
#
# Some labels may reasonably support more than one primary class. The primary
# class chosen by the LLM determines which interpretation applies.

PRIMARY_SUPPORT_LABELS: dict[str, set[str]] = {
    "critical_health_or_survival": {
        "improves_health",
        "prevents_health_deterioration",
        "improves_access_to_safe_water",
        "improves_sanitation",
        "improves_housing_safety",
        "improves_personal_safety",
        "meets_other_essential_household_need",
    },
    "health_safety_or_basic_need": {
        "improves_health",
        "prevents_health_deterioration",
        "improves_food_security",
        "improves_access_to_safe_water",
        "improves_sanitation",
        "improves_housing_safety",
        "improves_energy_access",
        "improves_personal_safety",
        "meets_other_essential_household_need",
    },
    "education_access_or_continuity": {
        "supports_education",
    },
    "creates_new_livelihood": {
        "creates_new_income_source",
        "increases_production_capacity",
        "increases_sales_or_inventory_volume",
        "expands_customer_access",
        "improves_product_quality_or_value",
    },
    "protects_existing_livelihood": {
        "protects_existing_income",
        "maintains_normal_business_operations",
        "improves_income_stability",
    },
    "expands_existing_livelihood": {
        "increases_production_capacity",
        "increases_profit_margin",
        "improves_product_quality_or_value",
        "expands_customer_access",
        "increases_sales_or_inventory_volume",
    },
    "maintains_existing_livelihood": {
        "maintains_normal_business_operations",
    },
    "meaningful_household_or_personal_improvement": {
        "improves_energy_access",
        "reduces_time_or_physical_burden",
    },
    "minor_immediate_opportunity": set(),
    "no_clear_immediate_impact": {
        "no_clear_immediate_livelihood_benefit",
        "no_clear_immediate_personal_benefit",
    },
}


# -------------------------------------------------------------------
# DISTINCT-IMPACT BOOSTERS
# -------------------------------------------------------------------
#
# These values apply only when the label describes an impact that is genuinely
# different from the selected primary class.
#
# Education and food security are intentionally large secondary benefits.
# The remaining values are scaled around those anchors.
#
# To prevent several near-duplicate labels from stacking, labels are assigned
# to booster groups. Only the highest-valued eligible label in each group
# contributes.

DISTINCT_BOOSTER_VALUES: dict[str, float] = {
    # Livelihood
    "creates_new_income_source": 0.80,
    "increases_production_capacity": 0.55,
    "increases_profit_margin": 0.55,
    "improves_product_quality_or_value": 0.50,
    "expands_customer_access": 0.50,
    "protects_existing_income": 0.65,
    "maintains_normal_business_operations": 0.30,
    "increases_sales_or_inventory_volume": 0.45,
    "improves_income_stability": 0.65,

    # Personal / household
    "improves_health": 0.80,
    "prevents_health_deterioration": 0.85,
    "improves_food_security": 0.80,
    "improves_access_to_safe_water": 0.80,
    "improves_sanitation": 0.70,
    "improves_housing_safety": 0.75,
    "supports_education": 0.70,
    "improves_energy_access": 0.40,
    "reduces_time_or_physical_burden": 0.45,
    "improves_personal_safety": 0.85,
    "meets_other_essential_household_need": 0.60,

    # No-clear labels never add points.
    "no_clear_immediate_livelihood_benefit": 0.0,
    "no_clear_immediate_personal_benefit": 0.0,
}

BOOSTER_GROUPS: dict[str, str] = {
    # Livelihood groups
    "creates_new_income_source": "new_livelihood",
    "increases_production_capacity": "livelihood_growth",
    "increases_profit_margin": "livelihood_growth",
    "improves_product_quality_or_value": "livelihood_growth",
    "expands_customer_access": "livelihood_growth",
    "increases_sales_or_inventory_volume": "livelihood_growth",
    "protects_existing_income": "livelihood_protection",
    "maintains_normal_business_operations": "livelihood_protection",
    "improves_income_stability": "income_stability",

    # Household groups
    "improves_health": "health_and_safety",
    "prevents_health_deterioration": "health_and_safety",
    "improves_personal_safety": "health_and_safety",
    "improves_access_to_safe_water": "basic_household_need",
    "improves_sanitation": "basic_household_need",
    "improves_housing_safety": "basic_household_need",
    "meets_other_essential_household_need": "basic_household_need",
    "improves_food_security": "food_security",
    "supports_education": "education",
    "improves_energy_access": "household_quality_of_life",
    "reduces_time_or_physical_burden": "household_quality_of_life",

    # No-clear labels
    "no_clear_immediate_livelihood_benefit": "none",
    "no_clear_immediate_personal_benefit": "none",
}

# A loan may have more than one genuinely separate secondary impact, but the
# cap prevents a long label list from overpowering the primary classification.
MAX_DISTINCT_IMPACT_BOOST = 1.50


# -------------------------------------------------------------------
# STRICT CLASSIFICATION SCHEMAS
# -------------------------------------------------------------------

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "primary_immediate_impact": {
            "type": "string",
            "enum": list(PRIMARY_CLASS_SCORES),
        },
        "immediate_livelihood_benefits": {
            "type": "array",
            "items": {"type": "string", "enum": LIVELIHOOD_LABELS},
        },
        "immediate_personal_household_benefits": {
            "type": "array",
            "items": {"type": "string", "enum": HOUSEHOLD_LABELS},
        },
        "explanation": {"type": "string"},
    },
    "required": [
        "primary_immediate_impact",
        "immediate_livelihood_benefits",
        "immediate_personal_household_benefits",
        "explanation",
    ],
    "additionalProperties": False,
}

ROUTING_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "needs_description": {"type": "boolean"},
        "description_need_reason": {"type": "string"},
        **OUTPUT_SCHEMA["properties"],
    },
    "required": [
        "needs_description",
        "description_need_reason",
        *OUTPUT_SCHEMA["required"],
    ],
    "additionalProperties": False,
}


def infer_assessment_unit(loan: dict[str, Any]) -> str:
    borrower_count = loan.get("borrower_count")
    try:
        if borrower_count is not None and float(borrower_count) > 1:
            return "group"
    except (TypeError, ValueError):
        pass
    return "individual"


def clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    return value


def row_to_loan(row: pd.Series) -> dict[str, Any]:
    return {
        "loan_id": clean_value(row.get("loan_id")),
        "loan_title": clean_value(row.get("loan_name")),
        "loan_description": clean_value(row.get("description")),
        "loan_use": clean_value(row.get("loan_use")),
        "sector": clean_value(row.get("sector")),
        "activity": clean_value(row.get("activity")),
        "country": clean_value(row.get("country")),
        "region": clean_value(row.get("town")),
        "borrower_count": clean_value(row.get("borrower_count")),
        "female_count": clean_value(row.get("female_count")),
        "male_count": clean_value(row.get("male_count")),
        "repayment_term_months": clean_value(row.get("repayment_term")),
    }


def format_first_pass_loan(loan: dict[str, Any]) -> str:
    activity = loan.get("activity")
    loan_use = loan.get("loan_use")

    return "\n".join(
        [
            "Evaluate this loan using only the first-pass fields.",
            "",
            f"Activity: {activity if activity is not None else 'Not provided'}",
            f"Loan use: {loan_use if loan_use is not None else 'Not provided'}",
        ]
    )


def format_description_pass_loan(
    loan: dict[str, Any],
    description_need_reason: str,
) -> str:
    activity = loan.get("activity")
    loan_use = loan.get("loan_use")
    description = loan.get("loan_description")

    return "\n".join(
        [
            "Resolve the first-pass ambiguity using the loan description.",
            "",
            f"First-pass ambiguity: {description_need_reason}",
            f"Activity: {activity if activity is not None else 'Not provided'}",
            f"Loan use: {loan_use if loan_use is not None else 'Not provided'}",
            (
                "Loan description: "
                f"{description if description is not None else 'Not provided'}"
            ),
        ]
    )


def normalize_classification(
    classification: dict[str, Any],
) -> dict[str, Any]:
    if not classification["immediate_livelihood_benefits"]:
        classification["immediate_livelihood_benefits"] = [
            "no_clear_immediate_livelihood_benefit"
        ]

    if not classification["immediate_personal_household_benefits"]:
        classification["immediate_personal_household_benefits"] = [
            "no_clear_immediate_personal_benefit"
        ]

    # Remove accidental duplicates while preserving model order.
    classification["immediate_livelihood_benefits"] = list(
        dict.fromkeys(classification["immediate_livelihood_benefits"])
    )
    classification["immediate_personal_household_benefits"] = list(
        dict.fromkeys(
            classification["immediate_personal_household_benefits"]
        )
    )

    return classification


def validate_classification(classification: dict[str, Any]) -> None:
    livelihood = classification["immediate_livelihood_benefits"]
    household = classification["immediate_personal_household_benefits"]

    if (
        "no_clear_immediate_livelihood_benefit" in livelihood
        and len(livelihood) > 1
    ):
        raise ValueError(
            "The model combined the no-clear livelihood label "
            "with a positive livelihood label."
        )

    if (
        "no_clear_immediate_personal_benefit" in household
        and len(household) > 1
    ):
        raise ValueError(
            "The model combined the no-clear household label "
            "with a positive household label."
        )


def calculate_immediate_impact_score(
    classification: dict[str, Any],
) -> dict[str, Any]:
    primary_class = classification["primary_immediate_impact"]
    primary_score = PRIMARY_CLASS_SCORES[primary_class]

    selected_labels = list(
        dict.fromkeys(
            classification["immediate_livelihood_benefits"]
            + classification["immediate_personal_household_benefits"]
        )
    )

    supporting_set = PRIMARY_SUPPORT_LABELS.get(primary_class, set())
    supporting_labels = [
        label
        for label in selected_labels
        if label in supporting_set
        and DISTINCT_BOOSTER_VALUES.get(label, 0.0) >= 0.0
    ]

    raw_robustness_boost = (
        len(supporting_labels) * SUPPORTING_LABEL_INCREMENT
    )
    robustness_boost = min(
        raw_robustness_boost,
        MAX_SUPPORTING_ROBUSTNESS_BOOST,
    )

    # Labels that directly support the primary class are excluded from the
    # larger distinct-impact booster. No-clear labels also earn no points.
    distinct_candidates = [
        {
            "label": label,
            "group": BOOSTER_GROUPS[label],
            "value": DISTINCT_BOOSTER_VALUES[label],
        }
        for label in selected_labels
        if label not in supporting_set
        and DISTINCT_BOOSTER_VALUES.get(label, 0.0) > 0.0
    ]

    # Keep only the highest-valued eligible label in each conceptual group.
    best_by_group: dict[str, dict[str, Any]] = {}
    for candidate in distinct_candidates:
        group = candidate["group"]
        current = best_by_group.get(group)
        if current is None or candidate["value"] > current["value"]:
            best_by_group[group] = candidate

    contributing_distinct_boosters = sorted(
        best_by_group.values(),
        key=lambda item: item["value"],
        reverse=True,
    )

    raw_distinct_boost = sum(
        item["value"] for item in contributing_distinct_boosters
    )
    distinct_boost = min(
        raw_distinct_boost,
        MAX_DISTINCT_IMPACT_BOOST,
    )

    uncapped_score = (
        primary_score
        + robustness_boost
        + distinct_boost
    )
    final_score = min(uncapped_score, MAX_SCORE)

    return {
        "primary_class": primary_class,
        "primary_score": round(primary_score, 3),
        "selected_labels": selected_labels,
        "primary_supporting_labels": supporting_labels,
        "supporting_label_increment": SUPPORTING_LABEL_INCREMENT,
        "raw_robustness_boost": round(raw_robustness_boost, 3),
        "robustness_boost": round(robustness_boost, 3),
        "distinct_booster_candidates": distinct_candidates,
        "contributing_distinct_boosters": contributing_distinct_boosters,
        "raw_distinct_impact_boost": round(raw_distinct_boost, 3),
        "distinct_impact_boost": round(distinct_boost, 3),
        "uncapped_score": round(uncapped_score, 3),
        "section_1_score": round(final_score, 2),
        "maximum_score": MAX_SCORE,
    }


def call_with_retry(
    request_function: Callable[[], Any],
    attempts: int = 4,
) -> Any:
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            return request_function()
        except Exception as error:
            last_error = error
            if attempt == attempts:
                break

            wait_seconds = 2 ** attempt
            print(
                f"Temporary API error. Retrying in "
                f"{wait_seconds} seconds..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"API request failed after {attempts} attempts: {last_error}"
    )


def classify_loan(
    client: OpenAI,
    loan: dict[str, Any],
) -> dict[str, Any]:
    def make_first_pass_request() -> Any:
        return client.responses.create(
            model=MODEL,
            instructions=FIRST_PASS_PROMPT,
            input=format_first_pass_loan(loan),
            text={
                "format": {
                    "type": "json_schema",
                    "name": "immediate_impact_first_pass",
                    "strict": True,
                    "schema": ROUTING_OUTPUT_SCHEMA,
                }
            },
            store=False,
        )

    first_response = call_with_retry(make_first_pass_request)
    if not first_response.output_text:
        raise RuntimeError("The first-pass model returned no output.")

    first_pass = json.loads(first_response.output_text)
    needs_description = bool(first_pass["needs_description"])
    description_need_reason = first_pass["description_need_reason"].strip()

    if needs_description and loan.get("loan_description"):
        def make_description_pass_request() -> Any:
            return client.responses.create(
                model=MODEL,
                instructions=DESCRIPTION_PASS_PROMPT,
                input=format_description_pass_loan(
                    loan,
                    description_need_reason,
                ),
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "immediate_impact_description_pass",
                        "strict": True,
                        "schema": OUTPUT_SCHEMA,
                    }
                },
                store=False,
            )

        description_response = call_with_retry(make_description_pass_request)
        if not description_response.output_text:
            raise RuntimeError("The description-pass model returned no output.")
        classification = json.loads(description_response.output_text)
        used_description = True
    else:
        classification = {
            key: first_pass[key]
            for key in OUTPUT_SCHEMA["properties"]
        }
        used_description = False

    classification = normalize_classification(classification)
    validate_classification(classification)
    classification["assessment_unit"] = infer_assessment_unit(loan)
    classification["_used_description"] = used_description
    classification["_description_requested"] = needs_description
    classification["_description_need_reason"] = description_need_reason
    return classification


def build_score_explanation(
    classification: dict[str, Any],
    scoring: dict[str, Any],
) -> str:
    score = scoring["section_1_score"]
    reason = classification["explanation"].strip()
    return f"Overall score: {score} out of 5. {reason}"


def empty_result_row(row: pd.Series) -> dict[str, Any]:
    result = row.to_dict()

    result.update(
        {
            "model_assessment_unit": "",
            "model_primary_impact": "",
            "model_livelihood_labels": "",
            "model_household_labels": "",
            "model_classification_explanation": "",
            "model_missing_information": "",
            "model_description_requested": "",
            "model_used_description": "",
            "model_description_need_reason": "",
            "primary_base_score": "",
            "robustness_boost": "",
            "distinct_impact_boost": "",
            "section_1_score": "",
            "score_explanation": "",
            "score_breakdown_json": "",
            "model_error": "",
        }
    )
    return result


def score_row(
    client: OpenAI,
    row: pd.Series,
) -> dict[str, Any]:
    result = empty_result_row(row)
    loan = row_to_loan(row)

    try:
        classification = classify_loan(client, loan)
        scoring = calculate_immediate_impact_score(classification)
        score_explanation = build_score_explanation(
            classification=classification,
            scoring=scoring,
        )

        result["model_assessment_unit"] = classification[
            "assessment_unit"
        ]
        result["model_primary_impact"] = classification[
            "primary_immediate_impact"
        ]
        result["model_livelihood_labels"] = "; ".join(
            classification["immediate_livelihood_benefits"]
        )
        result["model_household_labels"] = "; ".join(
            classification["immediate_personal_household_benefits"]
        )
        result["model_classification_explanation"] = classification[
            "explanation"
        ]
        result["model_missing_information"] = (
            classification["_description_need_reason"]
            if classification["_description_requested"]
            and not classification["_used_description"]
            else ""
        )
        result["model_description_requested"] = classification[
            "_description_requested"
        ]
        result["model_used_description"] = classification[
            "_used_description"
        ]
        result["model_description_need_reason"] = classification[
            "_description_need_reason"
        ]

        result["primary_base_score"] = scoring["primary_score"]
        result["robustness_boost"] = scoring["robustness_boost"]
        result["distinct_impact_boost"] = scoring[
            "distinct_impact_boost"
        ]
        result["section_1_score"] = scoring["section_1_score"]
        result["score_explanation"] = score_explanation
        result["score_breakdown_json"] = json.dumps(
            scoring,
            ensure_ascii=False,
        )

    except Exception as error:
        result["model_error"] = str(error)

    return result


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is missing.", file=sys.stderr)
        sys.exit(1)

    if not FIRST_PASS_PROMPT or not DESCRIPTION_PASS_PROMPT:
        print(
            "Insert the immediate-impact prompt into "
            "CLASSIFICATION_PROMPT before running.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not INPUT_FILE.exists():
        print(
            f"Could not find {INPUT_FILE} in the current folder.",
            file=sys.stderr,
        )
        sys.exit(1)

    source_df = pd.read_csv(INPUT_FILE)

    if len(source_df) < END_INDEX:
        print(
            f"{INPUT_FILE} has only {len(source_df)} rows; "
            f"at least {END_INDEX} are required.",
            file=sys.stderr,
        )
        sys.exit(1)

    test_df = source_df.iloc[START_INDEX:END_INDEX].copy()
    client = OpenAI()
    results: list[dict[str, Any]] = []

    for position, (_, row) in enumerate(test_df.iterrows(), start=19):
        loan_name = row.get("loan_name", "Unnamed loan")
        print(f"Scoring loan {position}: {loan_name}")

        result = score_row(client, row)
        results.append(result)

        # Save after every loan so partial work is not lost.
        pd.DataFrame(results).to_csv(
            OUTPUT_FILE,
            index=False,
        )

        if result["model_error"]:
            print(f"  Error: {result['model_error']}")
        else:
            print(
                f"  Immediate-impact score: "
                f"{result['section_1_score']}/5 "
                f"(base {result['primary_base_score']}, "
                f"robustness +{result['robustness_boost']}, "
                f"distinct +{result['distinct_impact_boost']})"
            )

    print(f"\nSaved {len(results)} results to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()