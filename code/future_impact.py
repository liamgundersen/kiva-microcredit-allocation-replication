"""
Future-impact classification and scoring for Kiva loans.

Design goals:
- One GPT-5-nano call per uncached loan.
- No web search.
- The model classifies concrete structural facts.
- Python deterministically converts those facts into a 0-5 Future Impact score.
- Runtime is measured and returned with every result.

Setup:
    pip install --upgrade openai
    export OPENAI_API_KEY="your_key"
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from openai import OpenAI


MODEL = "gpt-5-nano"


RESEARCH_PROMPT = r"""
Classify the future borrower or household impact of this Kiva loan.

Future impact means useful economic or personal value that continues after the
immediate use of the loan. Count only borrower-side or borrower-household
benefits. Do not count customer or community benefits.

Do not use web search.
Do not infer local demand, profits, borrower success, reinvestment, expansion,
market conditions, climate, infrastructure, or industry conditions unless they
are explicitly stated.

Loan use: {loan_use}
Activity: {activity}
Sector: {sector}
Country: {country}
Town or region: {town}
Description: {description}

First identify the financed purchase or use of funds.

PURCHASE TYPE

Choose one:

- one_time_consumption
- routine_inventory_or_restock
- recurring_production_input
- maintenance_or_repair
- durable_productive_asset
- startup_or_first_business_input
- capacity_expansion
- education_or_skill
- health_or_function_improvement
- durable_household_infrastructure
- other
- uncertain

Boundaries:

- ordinary merchandise or inventory replenishment =
  routine_inventory_or_restock
- seed, fertilizer, feed, ingredients, or another input consumed during a
  production cycle = recurring_production_input
- repair or maintenance that restores an existing asset =
  maintenance_or_repair
- equipment, machinery, tools, vehicles, or another asset usable repeatedly =
  durable_productive_asset
- inputs explicitly used to begin a new livelihood =
  startup_or_first_business_input
- added equipment, inventory, space, or productive capacity explicitly growing
  an existing livelihood = capacity_expansion
- tuition, credentials, or durable skill development = education_or_skill
- treatment or equipment with an explicitly lasting functional benefit =
  health_or_function_improvement
- housing, water, sanitation, energy, or similar improvements that physically
  persist = durable_household_infrastructure
- ordinary personal purchases that are consumed or used once =
  one_time_consumption
- when startup, expansion, durability, or persistence is not supported by the
  text, do not infer it

VALUE HORIZON

Choose one:

- one_time
- short
- medium
- long
- potentially_lifelong
- uncertain

Use these boundaries:

- one_time: useful value is substantially exhausted by one use or event
- short: normally less than about 6 months
- medium: normally about 6 months to 2 years
- long: normally more than 2 years
- potentially_lifelong: durable education, skills, permanent functional
  improvement, or another benefit reasonably capable of lasting for much of
  the borrower's life
- uncertain: the information does not support a reliable horizon

Do not classify routine inventory as long merely because the business may keep
operating. Score the financed purchase itself.

FUTURE EFFECT SIGNALS

Return true or false for each:

- preserves_existing_income_capacity
- creates_new_income_capacity
- adds_durable_productive_capacity
- supports_repeated_production_cycles
- creates_durable_skill_or_credential
- creates_persistent_health_or_function_benefit
- creates_persistent_household_infrastructure
- only_maintains_current_operations

Rules:

- routine restocking normally:
  only_maintains_current_operations=true
  and all new-capacity signals=false
- ordinary repair normally preserves existing capacity but does not create new
  capacity
- a durable asset may add durable productive capacity only when it adds or
  materially improves productive ability; a simple replacement may only
  preserve it
- do not infer repeated reinvestment from inventory
- do not infer new income capacity merely because higher sales are hoped for
- use only effects directly supported by the loan text

EVIDENCE STRENGTH

Choose one:

- low
- medium
- high

Use:
- high when the loan text explicitly states the financed mechanism and lasting
  effect
- medium when the financed item clearly implies the mechanism but the lasting
  effect is not fully described
- low when important details needed to establish future value are missing

The reason must be one short sentence.
Do not calculate a score.
Return only valid JSON matching the required schema.
""".strip()


PURCHASE_TYPES = [
    "one_time_consumption",
    "routine_inventory_or_restock",
    "recurring_production_input",
    "maintenance_or_repair",
    "durable_productive_asset",
    "startup_or_first_business_input",
    "capacity_expansion",
    "education_or_skill",
    "health_or_function_improvement",
    "durable_household_infrastructure",
    "other",
    "uncertain",
]

VALUE_HORIZONS = [
    "one_time",
    "short",
    "medium",
    "long",
    "potentially_lifelong",
    "uncertain",
]

EVIDENCE_LEVELS = ["low", "medium", "high"]


OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "financed_purchase": {"type": "string"},
        "purchase_type": {"type": "string", "enum": PURCHASE_TYPES},
        "value_horizon": {"type": "string", "enum": VALUE_HORIZONS},
        "preserves_existing_income_capacity": {"type": "boolean"},
        "creates_new_income_capacity": {"type": "boolean"},
        "adds_durable_productive_capacity": {"type": "boolean"},
        "supports_repeated_production_cycles": {"type": "boolean"},
        "creates_durable_skill_or_credential": {"type": "boolean"},
        "creates_persistent_health_or_function_benefit": {"type": "boolean"},
        "creates_persistent_household_infrastructure": {"type": "boolean"},
        "only_maintains_current_operations": {"type": "boolean"},
        "evidence_strength": {"type": "string", "enum": EVIDENCE_LEVELS},
        "reason": {"type": "string"},
    },
    "required": [
        "financed_purchase",
        "purchase_type",
        "value_horizon",
        "preserves_existing_income_capacity",
        "creates_new_income_capacity",
        "adds_durable_productive_capacity",
        "supports_repeated_production_cycles",
        "creates_durable_skill_or_credential",
        "creates_persistent_health_or_function_benefit",
        "creates_persistent_household_infrastructure",
        "only_maintains_current_operations",
        "evidence_strength",
        "reason",
    ],
}


HORIZON_SCORES = {
    "one_time": 0.5,
    "short": 1.5,
    "medium": 3.0,
    "long": 4.25,
    "potentially_lifelong": 5.0,
    "uncertain": 2.25,
}

PURCHASE_BASE_SCORES = {
    "one_time_consumption": 0.75,
    "routine_inventory_or_restock": 1.5,
    "recurring_production_input": 2.0,
    "maintenance_or_repair": 2.25,
    "durable_productive_asset": 3.25,
    "startup_or_first_business_input": 3.5,
    "capacity_expansion": 3.75,
    "education_or_skill": 4.0,
    "health_or_function_improvement": 3.75,
    "durable_household_infrastructure": 3.75,
    "other": 2.5,
    "uncertain": 2.25,
}

EVIDENCE_MULTIPLIERS = {
    "low": 0.88,
    "medium": 0.95,
    "high": 1.00,
}


def validate_prompt() -> None:
    if not RESEARCH_PROMPT:
        raise RuntimeError("RESEARCH_PROMPT is empty.")


def format_prompt(loan: dict[str, Any]) -> str:
    fields = {
        "loan_use": loan.get("loan_use", "") or "",
        "activity": loan.get("activity", "") or "",
        "sector": loan.get("sector", "") or "",
        "country": loan.get("country", "") or "",
        "town": loan.get("town", "") or "",
        "description": loan.get("description", "") or "",
    }
    return RESEARCH_PROMPT.format(**fields)


def normalize_result(result: dict[str, Any]) -> dict[str, Any]:
    purchase_type = result["purchase_type"]

    if purchase_type == "routine_inventory_or_restock":
        result["only_maintains_current_operations"] = True
        result["creates_new_income_capacity"] = False
        result["adds_durable_productive_capacity"] = False
        result["creates_durable_skill_or_credential"] = False
        result["creates_persistent_health_or_function_benefit"] = False
        result["creates_persistent_household_infrastructure"] = False
        if result["value_horizon"] in {"medium", "long", "potentially_lifelong"}:
            result["value_horizon"] = "short"

    elif purchase_type == "one_time_consumption":
        result["only_maintains_current_operations"] = False
        result["creates_new_income_capacity"] = False
        result["adds_durable_productive_capacity"] = False
        result["supports_repeated_production_cycles"] = False
        result["creates_durable_skill_or_credential"] = False
        result["creates_persistent_health_or_function_benefit"] = False
        result["creates_persistent_household_infrastructure"] = False
        result["value_horizon"] = "one_time"

    elif purchase_type == "maintenance_or_repair":
        result["creates_new_income_capacity"] = False

    return result


def calculate_future_score(result: dict[str, Any]) -> float:
    try:
        magnitude = PURCHASE_BASE_SCORES[result["purchase_type"]]
        duration = HORIZON_SCORES[result["value_horizon"]]
        evidence_multiplier = EVIDENCE_MULTIPLIERS[result["evidence_strength"]]
    except KeyError as exc:
        raise ValueError(f"Unknown future-impact label: {exc.args[0]}") from exc

    if result["creates_new_income_capacity"]:
        magnitude += 0.35
    if result["adds_durable_productive_capacity"]:
        magnitude += 0.30
    if result["creates_durable_skill_or_credential"]:
        magnitude += 0.40
    if result["creates_persistent_health_or_function_benefit"]:
        magnitude += 0.40
    if result["creates_persistent_household_infrastructure"]:
        magnitude += 0.35
    if result["only_maintains_current_operations"]:
        magnitude -= 0.25

    magnitude = max(0.5, min(5.0, magnitude))

    score = (
        5.0
        * (magnitude / 5.0) ** 0.65
        * (duration / 5.0) ** 0.35
        * evidence_multiplier
    )

    return round(max(0.0, min(5.0, score)), 2)


def research_future_impact(
    loan: dict[str, Any],
    *,
    client: OpenAI | None = None,
    model: str = MODEL,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    validate_prompt()

    if client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")
        client = OpenAI()

    model_started = time.perf_counter()

    response = client.responses.create(
        model=model,
        input=format_prompt(loan),
        text={
            "format": {
                "type": "json_schema",
                "name": "future_impact_classification",
                "strict": True,
                "schema": OUTPUT_SCHEMA,
            }
        },
    )

    model_elapsed = time.perf_counter() - model_started

    try:
        result = json.loads(response.output_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"The model returned invalid JSON:\n{response.output_text}"
        ) from exc

    result = normalize_result(result)
    result["future_impact_score"] = calculate_future_score(result)
    result["_model"] = model
    result["_response_id"] = response.id
    result["_web_search_calls"] = 0
    result["_model_elapsed_seconds"] = round(model_elapsed, 3)
    result["_total_elapsed_seconds"] = round(
        time.perf_counter() - total_started,
        3,
    )

    return result


def research_loans(
    loans: list[dict[str, Any]],
    *,
    output_path: str | None = None,
    client: OpenAI | None = None,
    model: str = MODEL,
) -> list[dict[str, Any]]:
    if client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")
        client = OpenAI()

    results: list[dict[str, Any]] = []
    batch_started = time.perf_counter()

    for index, loan in enumerate(loans, start=1):
        name = loan.get("name") or loan.get("test_name") or f"Loan {index}"
        print(f"Researching: {name}", flush=True)

        try:
            result = research_future_impact(loan, client=client, model=model)
            result["_loan_name"] = name
            results.append(result)

            print(
                f"  Purchase type: {result['purchase_type']}\n"
                f"  Horizon:       {result['value_horizon']}\n"
                f"  Evidence:      {result['evidence_strength']}\n"
                f"  Future score:  {result['future_impact_score']}\n"
                f"  Model time:    {result['_model_elapsed_seconds']:.3f}s\n"
                f"  Total time:    {result['_total_elapsed_seconds']:.3f}s"
            )
        except Exception as exc:
            results.append({"_loan_name": name, "_error": str(exc)})
            print(f"  ERROR: {exc}")

    batch_elapsed = time.perf_counter() - batch_started
    print(f"\nBatch elapsed time: {batch_elapsed:.3f}s")

    if output_path:
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)
        print(f"Saved results to {output_path}")

    return results


if __name__ == "__main__":
    SAMPLE_LOANS = [
        {
            "name": "Example loan",
            "loan_use": "to purchase a commercial sewing machine",
            "activity": "Tailoring",
            "sector": "Services",
            "country": "Iraq",
            "town": "",
            "description": "",
        }
    ]

    research_loans(
        SAMPLE_LOANS,
        output_path="future_impact_results.json",
    )