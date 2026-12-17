"""
Fast single-call Kiva community-impact classification.

Design:
    One model call per loan returns:
        - ownership structure, venture archetype, normal pathways, and five
          structural dimensions;
        - purchase type, structured effect signals, and proposed contribution.

    Python then:
        - assigns the community-potential label with the existing deterministic
          archetype engine;
        - canonicalizes borrower-side beneficiaries;
        - applies the existing deterministic contribution overrides;
        - calculates the same 65/35 weighted geometric-mean score.

No web search is used. Compared with the prior two-stage version, this cuts the
model requests from two per loan to one while preserving the deterministic
scoring logic.

Modes:
    TEST_MODE = "three"
        Runs Najat, Sri, and Sophea.

    TEST_MODE = "20"
        Loads a configurable slice from impact_test_set_50.csv.

Setup:
    pip install --upgrade openai pandas
    export OPENAI_API_KEY="your_key"

Run:
    python3 community_impact_deterministic_single_call.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Final

import pandas as pd
from openai import OpenAI


MODEL: Final = "gpt-5-nano"

# Use "three" for the hand-built examples or "20" for a CSV slice.
TEST_MODE = "20"

CSV_INPUT = Path("impact_test_set_50.csv")
START_ROW = 0
NUMBER_OF_CSV_LOANS = 10

if TEST_MODE == "three":
    OUTPUT_STEM = "community_impact_three_deterministic_single_call"
else:
    FIRST_LOAN_NUMBER = START_ROW + 1
    LAST_LOAN_NUMBER = START_ROW + NUMBER_OF_CSV_LOANS
    OUTPUT_STEM = (
        f"community_impact_loans_{FIRST_LOAN_NUMBER}_{LAST_LOAN_NUMBER}"
        "_deterministic_single_call"
    )

JSON_OUTPUT = Path(f"{OUTPUT_STEM}_results.json")
CSV_OUTPUT = Path(f"{OUTPUT_STEM}_summary.csv")

REQUEST_TIMEOUT_SECONDS = 120.0


# ---------------------------------------------------------------------------
# LABEL VALUES AND FINAL SCORE — PRESERVED
# ---------------------------------------------------------------------------

COMMUNITY_POTENTIAL_SCORES: Final[dict[str, float]] = {
    "minimal": 0.5,
    "limited": 1.5,
    "moderate": 3.5,
    "substantial": 4.5,
    "very_high": 5.0,
    "uncertain": 2.5,
}

LOAN_CONTRIBUTION_SCORES: Final[dict[str, float]] = {
    "none": 0.5,
    "minor": 1.25,
    "moderate": 3.5,
    "major": 4.5,
    "transformative": 5.0,
    "uncertain": 2.5,
}


def calculate_community_score(
    community_potential_label: str,
    loan_contribution_label: str,
) -> float:
    """Calculate the final score with the preserved 65/35 weighting."""
    potential = COMMUNITY_POTENTIAL_SCORES[community_potential_label]
    contribution = LOAN_CONTRIBUTION_SCORES[loan_contribution_label]
    score = (potential ** 0.65) * (contribution ** 0.35)
    return round(score, 2)


# ---------------------------------------------------------------------------
# SINGLE MODEL PROMPT
# ---------------------------------------------------------------------------

COMMUNITY_CLASSIFICATION_PROMPT = r"""
Classify this Kiva loan for community-impact scoring.

Community impact means direct or normally recurring benefits received by people
outside the borrower-side group. Do not use web search. Do not infer local
scarcity, future hiring, future expansion, or borrower success.

Loan use: {loan_use}
Activity: {activity}
Sector: {sector}
Description: {description}

Return only the minimum structured facts Python needs.

ownership_structure:
- individual_business
- borrowing_group
- community_serving_organization
- non_business_personal
- uncertain

business_archetype:
- non_business_personal
- nonessential_retail
- essential_goods_retail
- basic_local_service
- skilled_trade_or_workshop
- smallholder_food_production
- livestock_food_production
- food_preparation_or_sales
- transport_or_logistics
- digital_or_information_access
- essential_health_water_sanitation_energy
- education_or_training_provider
- community_infrastructure_or_shared_resource
- other_community_facing_venture
- uncertain

Archetype boundaries:
- discretionary resale, fashion, cosmetics, accessories = nonessential_retail
- staple foods, groceries, basic household supplies, cooking fuel = essential_goods_retail
- beauty, photography, and similar owner-operated convenience services = basic_local_service
- repair, fabrication, construction, mechanics, carpentry, welding, tailoring = skilled_trade_or_workshop
- crop farming = smallholder_food_production
- food-producing livestock = livestock_food_production
- prepared meals or bakeries = food_preparation_or_sales
- transport or delivery = transport_or_logistics
- communications or information access = digital_or_information_access
- health, water, sanitation, essential energy, assistive, or safety services/products = essential_health_water_sanitation_energy
- schools or training providers = education_or_training_provider
- shared systems used by many people = community_infrastructure_or_shared_resource
- personal tuition, treatment, housing, consumption, or emergencies without a community-facing venture = non_business_personal

Rate normal venture structure, independently of the financed purchase:
- necessity_and_depth: low, medium, or high
- normal_reach: low, medium, or high
- persistence_and_repeatability: low, medium, or high
- access_additionality: low, medium, or high
- employment_and_skill: low, medium, or high

Do not infer geographic scarcity. Do not infer employment merely because hiring
is possible.

purchase_type:
- unrelated_or_personal
- routine_operating_input
- routine_inventory_or_restock
- replacement_or_maintenance
- startup_or_first_inventory
- durable_productive_asset
- capacity_expansion
- new_product_or_service_line
- new_location_or_delivery_channel
- essential_product_distribution
- community_infrastructure_or_institutional_asset
- uncertain

Return these effect signals:
- maintains_existing_output_only
- meaningfully_increases_output_capacity
- creates_new_community_facing_service
- creates_durable_capacity
- creates_or_supports_non_household_work
- expected_duration: short, medium, or long

Contribution label:
- none
- minor
- moderate
- major
- transformative
- uncertain

Rules:
- personal purchases, individual tuition, and individual treatment = none
- routine inventory, ordinary supplies, seed, fertilizer, feed, rent, and small maintenance = minor
- higher hoped-for sales, yields, profits, variety, or possible hiring do not make routine inputs moderate
- one useful durable asset or genuine new product/service line may be moderate
- several assets, a staffed location/channel, major durable expansion, broad essential distribution, or major institutional capacity may be major
- transformative requires unusually broad, explicit structural change
- when startup or expansion is unclear, assume continuation
- use uncertain instead of inventing facts

Routine inventory normally means:
maintains_existing_output_only=true,
meaningfully_increases_output_capacity=false,
creates_durable_capacity=false,
expected_duration=short.

Return only valid JSON matching the schema.
""".strip()


# ---------------------------------------------------------------------------
# PYTHON-CONTROLLED POTENTIAL ENGINE
# ---------------------------------------------------------------------------

POTENTIAL_ORDER: Final[list[str]] = [
    "minimal",
    "limited",
    "moderate",
    "substantial",
    "very_high",
]

# These are deliberately broad venture-level baselines. The purpose is stable
# comparison across loans, not a bespoke rule for every activity.
ARCHETYPE_BASELINE = {
    "non_business_personal": "minimal",
    "nonessential_retail": "minimal",
    "essential_goods_retail": "moderate",
    "basic_local_service": "limited",
    "skilled_trade_or_workshop": "moderate",
    "smallholder_food_production": "moderate",
    "livestock_food_production": "moderate",
    "food_preparation_or_sales": "moderate",
    "transport_or_logistics": "moderate",
    "digital_or_information_access": "moderate",
    "essential_health_water_sanitation_energy": "substantial",
    "education_or_training_provider": "substantial",
    "community_infrastructure_or_shared_resource": "very_high",
}

DIMENSION_VALUE: Final[dict[str, int]] = {"low": 0, "medium": 1, "high": 2}


def canonical_borrower_side_beneficiaries(ownership_structure: str) -> list[str]:
    """Create borrower-side beneficiaries deterministically."""
    if ownership_structure == "borrowing_group":
        return ["the named borrowing-group members", "their households"]
    if ownership_structure == "community_serving_organization":
        return ["the borrowing organization"]
    if ownership_structure in {"individual_business", "non_business_personal"}:
        return ["the borrower", "the borrower's household"]
    return ["uncertain borrower-side group"]


def determine_community_potential(
    *,
    ownership_structure: str,
    business_archetype: str,
    dimension_ratings: dict[str, str],
) -> tuple[str, list[str]]:
    """
    Determine potential from a fixed archetype baseline and narrow rules.

    The archetype controls the normal label. Dimensions can only trigger
    explicitly defined structural exceptions. They are not freely averaged.
    """
    if business_archetype == "uncertain" or ownership_structure == "uncertain":
        return "uncertain", ["venture type or ownership structure is uncertain"]

    baseline = ARCHETYPE_BASELINE[business_archetype]
    applied_rules = [f"archetype baseline: {business_archetype} -> {baseline}"]

    if business_archetype == "non_business_personal":
        return "minimal", applied_rules + [
            "personal or household use has no direct community-facing venture"
        ]

    n = DIMENSION_VALUE[dimension_ratings["necessity_and_depth"]]
    r = DIMENSION_VALUE[dimension_ratings["normal_reach"]]
    p = DIMENSION_VALUE[dimension_ratings["persistence_and_repeatability"]]
    a = DIMENSION_VALUE[dimension_ratings["access_additionality"]]
    e = DIMENSION_VALUE[dimension_ratings["employment_and_skill"]]

    # Hard consistency bands. These keep comparable ventures aligned while still
    # allowing broad structural differences in reach, essentiality, durability,
    # and access to affect the result.

    if business_archetype == "nonessential_retail":
        if r == 2 or e >= 1:
            return "limited", applied_rules + [
                "nonessential resale remains limited even when it has broader reach "
                "or some normal non-household employment"
            ]
        return "minimal", applied_rules + [
            "ordinary discretionary resale creates little community benefit beyond "
            "normal market exchange"
        ]

    if business_archetype == "essential_goods_retail":
        if n == 2 and a == 2 and r == 2 and p >= 1:
            return "substantial", applied_rules + [
                "broad and difficult-to-replace access to essential everyday goods"
            ]
        if n == 0 or (a == 0 and r == 0):
            return "limited", applied_rules + [
                "essential goods are sold, but the venture adds little access beyond "
                "readily available alternatives"
            ]
        return "moderate", applied_rules + [
            "recurring local access to staple foods or essential household goods is "
            "a meaningful community benefit"
        ]

    if business_archetype == "smallholder_food_production":
        if n == 2 and r == 2 and p >= 1 and a >= 1:
            return "substantial", applied_rules + [
                "the operation normally supplies an unusually broad local population "
                "with essential staple food"
            ]
        if r == 0 and a == 0:
            return "limited", applied_rules + [
                "production is primarily household-scale with little normal market "
                "reach beyond the borrower-side group"
            ]
        return "moderate", applied_rules + [
            "recurring production of staple crops contributes meaningfully to local "
            "food availability and market supply"
        ]

    if business_archetype == "livestock_food_production":
        if n == 2 and r == 2 and p >= 1 and a >= 1:
            return "substantial", applied_rules + [
                "the operation normally supplies an unusually broad local population "
                "with important animal-source food"
            ]
        if r == 0 and a == 0:
            return "limited", applied_rules + [
                "production is primarily household-scale with little normal market "
                "reach beyond the borrower-side group"
            ]
        return "moderate", applied_rules + [
            "recurring livestock production contributes meaningfully to local food "
            "availability and protein supply"
        ]

    if business_archetype == "basic_local_service":
        if n == 2 and a == 2 and r >= 1 and p >= 1:
            return "substantial", applied_rules + [
                "the service addresses an important need and is difficult to replace "
                "for a meaningful local user base"
            ]
        if n >= 1 and a >= 1 and p >= 1:
            return "moderate", applied_rules + [
                "the venture provides a useful recurring service with meaningful local "
                "access value"
            ]
        return "limited", applied_rules + [
            "the main effect is localized convenience or a narrow personal service"
        ]

    if business_archetype == "skilled_trade_or_workshop":
        if n == 0 and e == 0 and a == 0:
            return "limited", applied_rules + [
                "the venture provides little meaningful repair, fabrication, safety, "
                "or skill-development value"
            ]
        if e == 2 and r >= 1 and p >= 1:
            return "substantial", applied_rules + [
                "structured skilled employment or apprenticeship is intrinsic at the "
                "venture's normal scale"
            ]
        return "moderate", applied_rules + [
            "practical repair, fabrication, construction, or transferable trade skills "
            "create meaningful local value"
        ]

    if business_archetype == "food_preparation_or_sales":
        if n == 2 and a == 2 and r == 2 and p >= 1:
            return "substantial", applied_rules + [
                "the venture normally provides broad, difficult-to-replace access to "
                "affordable meals or prepared food"
            ]
        if n == 0 and a == 0:
            return "limited", applied_rules + [
                "the business mainly provides discretionary food purchases or ordinary "
                "convenience"
            ]
        return "moderate", applied_rules + [
            "recurring access to affordable prepared food or meals is a meaningful "
            "local service"
        ]

    if business_archetype in {
        "transport_or_logistics",
        "digital_or_information_access",
    }:
        if n == 2 and r == 2 and p == 2 and a == 2:
            return "very_high", applied_rules + [
                "the venture normally provides broad, durable, and difficult-to-replace "
                "mobility or information access"
            ]
        if n == 2 and r == 2 and p >= 1 and a >= 1:
            return "substantial", applied_rules + [
                "the venture provides important access to a broad local user base"
            ]
        if n == 0 and a == 0:
            return "limited", applied_rules + [
                "the service lacks meaningful access additionality"
            ]
        return "moderate", applied_rules + [
            "the venture provides useful recurring mobility or information access at "
            "a realistic local scale"
        ]

    if business_archetype == "essential_health_water_sanitation_energy":
        if n == 2 and p == 2 and a == 2 and r >= 1:
            return "very_high", applied_rules + [
                "essential health, water, sanitation, energy, assistive, or safety "
                "benefits are durable, difficult to replace, and reach a meaningful "
                "local population"
            ]
        if n == 2 and p >= 1 and a >= 1:
            return "substantial", applied_rules + [
                "the venture provides a strong and recurring essential health, water, "
                "sanitation, energy, assistive, or safety benefit"
            ]
        return "moderate", applied_rules + [
            "the venture provides an essential benefit, but its normal reach, duration, "
            "or access additionality is comparatively narrow"
        ]

    if business_archetype == "education_or_training_provider":
        if n == 2 and p == 2 and r >= 1 and a >= 1:
            return "very_high", applied_rules + [
                "the institution provides durable education or training benefits to a "
                "meaningful recurring learner population"
            ]
        if n >= 1 and p >= 1 and r >= 1:
            return "substantial", applied_rules + [
                "the venture directly provides recurring education or structured "
                "training to community users"
            ]
        return "moderate", applied_rules + [
            "education or training benefits are real but narrow in normal reach or "
            "duration"
        ]

    if business_archetype == "community_infrastructure_or_shared_resource":
        if n == 2 and p == 2 and r >= 1 and a >= 1:
            return "very_high", applied_rules + [
                "the shared resource provides broad, durable, and important community "
                "access over time"
            ]
        if p >= 1 and r >= 1 and a >= 1:
            return "substantial", applied_rules + [
                "the shared resource creates significant recurring access for multiple "
                "community users"
            ]
        return "moderate", applied_rules + [
            "the resource benefits multiple users but has limited normal reach, "
            "durability, or access additionality"
        ]

    if business_archetype == "other_community_facing_venture":
        high_count = sum(value == 2 for value in (n, r, p, a, e))
        medium_or_high_count = sum(value >= 1 for value in (n, r, p, a, e))

        if n == 2 and r >= 1 and p == 2 and a >= 1:
            return "very_high", applied_rules + [
                "the venture combines deep benefit, durable operation, meaningful "
                "reach, and strong access additionality"
            ]
        if high_count >= 3 and n == 2:
            return "substantial", applied_rules + [
                "multiple structural dimensions are high, including benefit depth"
            ]
        if medium_or_high_count >= 3 and (n >= 1 or e >= 1):
            return "moderate", applied_rules + [
                "multiple structural dimensions create meaningful local impact"
            ]
        if medium_or_high_count >= 1:
            return "limited", applied_rules + [
                "the community-facing effect is real but narrow or weakly additional"
            ]
        return "minimal", applied_rules + [
            "the venture creates little benefit beyond ordinary market exchange"
        ]
    raise ValueError(f"Unhandled business archetype: {business_archetype}")


def build_potential_reason(
    *,
    business_archetype: str,
    normal_scale_assumption: str,
    dimension_ratings: dict[str, str],
    community_potential: str,
    applied_rules: list[str],
) -> str:
    """Build a concise, deterministic reason from the locked classification."""
    dimensions = (
        f"necessity={dimension_ratings['necessity_and_depth']}, "
        f"reach={dimension_ratings['normal_reach']}, "
        f"persistence={dimension_ratings['persistence_and_repeatability']}, "
        f"access additionality={dimension_ratings['access_additionality']}, "
        f"employment/skill={dimension_ratings['employment_and_skill']}"
    )
    rule_summary = applied_rules[-1]
    return (
        f"At the assumed normal scale ({normal_scale_assumption}), the venture is "
        f"classified as {business_archetype}. Its structural profile is {dimensions}. "
        f"The Python potential engine assigns {community_potential} because {rule_summary}."
    )



def deterministic_normal_scale_assumption(
    ownership_structure: str,
    business_archetype: str,
) -> str:
    """Build a short normal-scale description without another model call."""
    ownership_prefix = {
        "individual_business": "A small owner-operated",
        "borrowing_group": "A small member-run",
        "community_serving_organization": "A locally serving",
        "non_business_personal": "A non-business personal",
        "uncertain": "An uncertain",
    }[ownership_structure]

    archetype_text = {
        "non_business_personal": "loan with no community-facing venture.",
        "nonessential_retail": "retail venture selling discretionary goods to local customers.",
        "essential_goods_retail": "retail venture supplying essential everyday goods locally.",
        "basic_local_service": "service venture serving a narrow local clientele.",
        "skilled_trade_or_workshop": "trade or workshop serving local customers.",
        "smallholder_food_production": "food-producing farm supplying household or local markets.",
        "livestock_food_production": "livestock operation supplying household or local food markets.",
        "food_preparation_or_sales": "prepared-food venture serving local customers.",
        "transport_or_logistics": "transport or delivery venture serving local users.",
        "digital_or_information_access": "information or communications service serving local users.",
        "essential_health_water_sanitation_energy": "essential-service venture serving local users.",
        "education_or_training_provider": "education or training provider serving recurring learners.",
        "community_infrastructure_or_shared_resource": "shared community resource used by multiple people.",
        "other_community_facing_venture": "community-facing venture operating at a modest local scale.",
        "uncertain": "venture whose normal structure cannot be identified confidently.",
    }[business_archetype]
    return f"{ownership_prefix} {archetype_text}"


def deterministic_pathways(
    ownership_structure: str,
    business_archetype: str,
    employment_and_skill: str,
) -> tuple[str, list[str]]:
    """Infer pathways from the locked structure."""
    if (
        ownership_structure == "non_business_personal"
        or business_archetype == "non_business_personal"
    ):
        return "none", []

    primary = "customer_user_or_community_service"
    additional: list[str] = []
    if employment_and_skill in {"medium", "high"}:
        additional.append("employee_work_quality_or_skill")
    return primary, additional


def deterministic_business_name(loan: dict[str, Any]) -> str:
    """Return a concise identifier without asking the model to write one."""
    activity = str(loan.get("activity", "") or "").strip()
    if activity:
        return activity
    return "community-facing venture"

# ---------------------------------------------------------------------------
# STRICT SINGLE-CALL OUTPUT SCHEMA
# ---------------------------------------------------------------------------

OWNERSHIP_STRUCTURES: Final[list[str]] = [
    "individual_business",
    "borrowing_group",
    "community_serving_organization",
    "non_business_personal",
    "uncertain",
]

BUSINESS_ARCHETYPES: Final[list[str]] = list(ARCHETYPE_BASELINE)

PATHWAYS: Final[list[str]] = [
    "customer_user_or_community_service",
    "employee_work_quality_or_skill",
    "none",
]

PURCHASE_TYPES: Final[list[str]] = [
    "unrelated_or_personal",
    "routine_operating_input",
    "routine_inventory_or_restock",
    "replacement_or_maintenance",
    "startup_or_first_inventory",
    "durable_productive_asset",
    "capacity_expansion",
    "new_product_or_service_line",
    "new_location_or_delivery_channel",
    "essential_product_distribution",
    "community_infrastructure_or_institutional_asset",
    "uncertain",
]

COMMUNITY_CLASSIFICATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "ownership_structure": {
            "type": "string",
            "enum": OWNERSHIP_STRUCTURES,
        },
        "business_archetype": {
            "type": "string",
            "enum": BUSINESS_ARCHETYPES,
        },
        "dimension_ratings": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                name: {"type": "string", "enum": ["low", "medium", "high"]}
                for name in [
                    "necessity_and_depth",
                    "normal_reach",
                    "persistence_and_repeatability",
                    "access_additionality",
                    "employment_and_skill",
                ]
            },
            "required": [
                "necessity_and_depth",
                "normal_reach",
                "persistence_and_repeatability",
                "access_additionality",
                "employment_and_skill",
            ],
        },
        "maintains_existing_output_only": {"type": "boolean"},
        "meaningfully_increases_output_capacity": {"type": "boolean"},
        "creates_new_community_facing_service": {"type": "boolean"},
        "creates_durable_capacity": {"type": "boolean"},
        "creates_or_supports_non_household_work": {"type": "boolean"},
        "expected_duration": {
            "type": "string",
            "enum": ["short", "medium", "long"],
        },
        "purchase_type": {
            "type": "string",
            "enum": PURCHASE_TYPES,
        },
        "loan_contribution": {
            "type": "string",
            "enum": list(LOAN_CONTRIBUTION_SCORES),
        },
    },
    "required": [
        "ownership_structure",
        "business_archetype",
        "dimension_ratings",
        "maintains_existing_output_only",
        "meaningfully_increases_output_capacity",
        "creates_new_community_facing_service",
        "creates_durable_capacity",
        "creates_or_supports_non_household_work",
        "expected_duration",
        "purchase_type",
        "loan_contribution",
    ],
}


# ---------------------------------------------------------------------------
# CONTRIBUTION POST-PROCESSING
# ---------------------------------------------------------------------------

CONTRIBUTION_ORDER: Final[list[str]] = [
    "none",
    "minor",
    "moderate",
    "major",
    "transformative",
]


def max_contribution_label(first: str, second: str) -> str:
    """Return the higher contribution label according to CONTRIBUTION_ORDER."""
    if first == "uncertain":
        return second
    if second == "uncertain":
        return first

    return max(
        (first, second),
        key=CONTRIBUTION_ORDER.index,
    )


def enforce_contribution_rules(
    *,
    ownership_structure: str,
    business_archetype: str,
    community_potential: str,
    purchase_type: str,
    model_label: str,
    maintains_existing_output_only: bool,
    meaningfully_increases_output_capacity: bool,
    creates_new_community_facing_service: bool,
    creates_durable_capacity: bool,
    creates_or_supports_non_household_work: bool,
    expected_duration: str,
) -> tuple[str, list[str]]:
    """Apply deterministic contribution rules using structured effect signals."""

    if model_label == "uncertain" or purchase_type == "uncertain":
        return "uncertain", ["purchase type or contribution is uncertain"]

    if (
        ownership_structure == "non_business_personal"
        or business_archetype == "non_business_personal"
    ):
        return "none", [
            "non-business personal loan has no direct community-facing purchase"
        ]

    if purchase_type == "unrelated_or_personal":
        return "none", ["purchase is unrelated or personal"]

    # Ordinary resale stock remains minor regardless of optimistic model wording.
    if purchase_type == "routine_inventory_or_restock":
        return "minor", [
            "routine inventory mainly maintains ordinary product availability"
        ]

    # Replacement and maintenance are minor unless they restore a durable,
    # important community-serving system.
    if purchase_type == "replacement_or_maintenance":
        if (
            business_archetype
            in {
                "essential_health_water_sanitation_energy",
                "education_or_training_provider",
                "community_infrastructure_or_shared_resource",
            }
            and creates_durable_capacity
            and expected_duration == "long"
        ):
            return "moderate", [
                "durable restoration of an important community-serving system"
            ]

        return "minor", [
            "replacement or maintenance mainly preserves existing capacity"
        ]

    # Operating inputs are not automatically minor. They may be moderate when
    # they materially increase community-facing output beyond routine
    # continuation for more than one short cycle.
    if purchase_type == "routine_operating_input":
        if (
            meaningfully_increases_output_capacity
            and not maintains_existing_output_only
            and community_potential
            in {"moderate", "substantial", "very_high"}
            and expected_duration in {"medium", "long"}
        ):
            return "moderate", [
                "productive inputs materially increase community-facing output "
                "beyond routine continuation"
            ]

        return "minor", [
            "routine operating inputs mainly sustain existing output or create "
            "only a small short-term increase"
        ]

    # Durable assets are scored from their actual structural effect.
    if purchase_type == "durable_productive_asset":
        if creates_new_community_facing_service:
            return "major", [
                "durable asset creates a genuinely new community-facing service"
            ]

        if (
            creates_durable_capacity
            and meaningfully_increases_output_capacity
        ):
            return "moderate", [
                "durable asset creates meaningful productive or service capacity"
            ]

        return "minor", [
            "durable asset mainly replaces equipment or improves quality without "
            "meaningful capacity expansion"
        ]

    # Explicit new service or work signals prevent understatement.
    if (
        creates_new_community_facing_service
        or creates_or_supports_non_household_work
    ) and expected_duration == "long":
        return max_contribution_label(model_label, "moderate"), [
            "purchase creates a lasting new service or explicit non-household work"
        ]

    return model_label, [
        "model label retained because no deterministic override applies"
    ]


# ---------------------------------------------------------------------------
# TEST DATA AND CSV LOADING
# ---------------------------------------------------------------------------

THREE_TEST_LOANS: list[dict[str, Any]] = [
    {
        "test_id": 1,
        "loan_id": "",
        "name": "Najat — tailoring machines",
        "loan_use": "to purchase two tailoring machines and add more goods to inventory",
        "activity": "Tailoring",
        "sector": "Services",
        "country": "Iraq",
        "town": "",
        "description": (
            "Najat has been a professional tailor for four years. She makes, "
            "repairs, and alters clothing. She is applying for a loan to "
            "purchase two tailoring machines and add more goods to her inventory."
        ),
    },
    {
        "test_id": 2,
        "loan_id": 972644,
        "name": "Sri — water-filter resale inventory",
        "loan_use": (
            "to purchase 10 water purifiers to sell to community members, "
            "providing safe drinking water"
        ),
        "activity": "Home Products Sales",
        "sector": "Retail",
        "country": "Indonesia",
        "town": "Malang",
        "description": (
            "Sri became a reseller of Nazava water filters. The loan will allow "
            "her to buy 10 filters and sell them on consignment to her community."
        ),
    },
    {
        "test_id": 3,
        "loan_id": "",
        "name": "Sophea — fertilizer for farming",
        "loan_use": "to buy fertilizers for her farmland",
        "activity": "Farming",
        "sector": "Agriculture",
        "country": "Cambodia",
        "town": "Battambang province, Kos Krolo district",
        "description": (
            "Sophea grows cassava and rice. She is applying for a loan to buy "
            "fertilizers for her farmland and hopes to increase crop yields."
        ),
    },
]


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def load_csv_loans(csv_path: Path, number_of_loans: int) -> list[dict[str, Any]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find {csv_path}. Keep it in the same folder as this script."
        )

    frame = pd.read_csv(csv_path).iloc[
        START_ROW : START_ROW + number_of_loans
    ].copy()

    required_columns = {
        "test_id",
        "loan_id",
        "loan_name",
        "description",
        "loan_use",
        "sector",
        "activity",
        "country",
        "town",
    }
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"The CSV is missing required columns: {sorted(missing)}")

    loans: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        loan_id: int | str = ""
        if not pd.isna(row["loan_id"]):
            loan_id = int(row["loan_id"])

        loans.append(
            {
                "test_id": int(row["test_id"]),
                "loan_id": loan_id,
                "name": clean_text(row["loan_name"]),
                "loan_use": clean_text(row["loan_use"]),
                "activity": clean_text(row["activity"]),
                "sector": clean_text(row["sector"]),
                "country": clean_text(row["country"]),
                "town": clean_text(row["town"]),
                "description": clean_text(row["description"]),
            }
        )

    return loans


def choose_loans() -> list[dict[str, Any]]:
    if TEST_MODE == "three":
        return THREE_TEST_LOANS
    if TEST_MODE == "20":
        return load_csv_loans(CSV_INPUT, NUMBER_OF_CSV_LOANS)
    raise ValueError('TEST_MODE must be either "three" or "20".')


# ---------------------------------------------------------------------------
# SINGLE MODEL CALL
# ---------------------------------------------------------------------------


def format_prompt(loan: dict[str, Any]) -> str:
    return COMMUNITY_CLASSIFICATION_PROMPT.format(
        loan_use=loan.get("loan_use", "") or "",
        activity=loan.get("activity", "") or "",
        sector=loan.get("sector", "") or "",
        description=loan.get("description", "") or "",
    )


def parse_json_response(response: Any) -> dict[str, Any]:
    try:
        return json.loads(response.output_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Model returned invalid JSON:\n{response.output_text}"
        ) from exc


def classify_community_impact(
    loan: dict[str, Any],
    *,
    client: OpenAI,
) -> tuple[dict[str, Any], str]:
    response = client.responses.create(
        model=MODEL,
        input=format_prompt(loan),
        text={
            "format": {
                "type": "json_schema",
                "name": "community_impact_single_call",
                "strict": True,
                "schema": COMMUNITY_CLASSIFICATION_SCHEMA,
            }
        },
        store=False,
    )
    return parse_json_response(response), response.id


def evaluate_loan(
    loan: dict[str, Any],
    *,
    client: OpenAI,
) -> dict[str, Any]:
    classification, response_id = classify_community_impact(loan, client=client)

    ownership = classification["ownership_structure"]
    archetype = classification["business_archetype"]
    dimensions = classification["dimension_ratings"]

    business_name = deterministic_business_name(loan)
    normal_scale = deterministic_normal_scale_assumption(
        ownership,
        archetype,
    )
    primary_pathway, additional_pathways = deterministic_pathways(
        ownership,
        archetype,
        dimensions["employment_and_skill"],
    )
    borrower_side = canonical_borrower_side_beneficiaries(ownership)

    potential_label, potential_rules = determine_community_potential(
        ownership_structure=ownership,
        business_archetype=archetype,
        dimension_ratings=dimensions,
    )

    potential_reason = build_potential_reason(
        business_archetype=archetype,
        normal_scale_assumption=normal_scale,
        dimension_ratings=dimensions,
        community_potential=potential_label,
        applied_rules=potential_rules,
    )

    final_contribution, contribution_rules = enforce_contribution_rules(
        ownership_structure=ownership,
        business_archetype=archetype,
        community_potential=potential_label,
        purchase_type=classification["purchase_type"],
        model_label=classification["loan_contribution"],
        maintains_existing_output_only=classification[
            "maintains_existing_output_only"
        ],
        meaningfully_increases_output_capacity=classification[
            "meaningfully_increases_output_capacity"
        ],
        creates_new_community_facing_service=classification[
            "creates_new_community_facing_service"
        ],
        creates_durable_capacity=classification["creates_durable_capacity"],
        creates_or_supports_non_household_work=classification[
            "creates_or_supports_non_household_work"
        ],
        expected_duration=classification["expected_duration"],
    )

    model_contribution = classification["loan_contribution"]
    contribution_reason = contribution_rules[-1]

    result = {
        "business_or_organization": business_name,
        "ownership_structure": ownership,
        "business_archetype": archetype,
        "normal_scale_assumption": normal_scale,
        "primary_community_impact_pathway": primary_pathway,
        "additional_community_impact_pathways": additional_pathways,
        "dimension_ratings": dimensions,
        "classification_evidence": [],
        "classification_uncertainties": [],
        "maintains_existing_output_only": classification[
            "maintains_existing_output_only"
        ],
        "meaningfully_increases_output_capacity": classification[
            "meaningfully_increases_output_capacity"
        ],
        "creates_new_community_facing_service": classification[
            "creates_new_community_facing_service"
        ],
        "creates_durable_capacity": classification[
            "creates_durable_capacity"
        ],
        "creates_or_supports_non_household_work": classification[
            "creates_or_supports_non_household_work"
        ],
        "expected_duration": classification["expected_duration"],
        "purchase_type": classification["purchase_type"],
        "loan_contribution": final_contribution,
        "loan_contribution_reason": contribution_reason,
        "contribution_uncertainties": [],
        "borrower_side_beneficiaries": borrower_side,
        "community_potential": potential_label,
        "community_potential_reason": potential_reason,
        "potential_rule_trace": potential_rules,
        "model_loan_contribution": model_contribution,
        "contribution_rule_trace": contribution_rules,
        "community_impact_score": calculate_community_score(
            potential_label,
            final_contribution,
        ),
        "_model": MODEL,
        "_web_search_calls": 0,
        "_response_id": response_id,
    }
    return result


# ---------------------------------------------------------------------------
# SAVE / RESUME
# ---------------------------------------------------------------------------


def load_existing_results() -> list[dict[str, Any]]:
    if not JSON_OUTPUT.exists():
        return []
    try:
        with JSON_OUTPUT.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_json(results: list[dict[str, Any]]) -> None:
    temp_path = JSON_OUTPUT.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    temp_path.replace(JSON_OUTPUT)


def save_summary_csv(
    loans: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> None:
    fields = [
        "test_id",
        "loan_id",
        "loan_name",
        "business_or_organization",
        "ownership_structure",
        "borrower_side_beneficiaries",
        "business_archetype",
        "normal_scale_assumption",
        "primary_community_impact_pathway",
        "additional_community_impact_pathways",
        "necessity_and_depth",
        "normal_reach",
        "persistence_and_repeatability",
        "access_additionality",
        "employment_and_skill",
        "community_potential",
        "community_potential_reason",
        "potential_rule_trace",
        "purchase_type",
        "model_loan_contribution",
        "loan_contribution",
        "loan_contribution_reason",
        "contribution_rule_trace",
        "community_impact_score",
        "error",
    ]

    loan_lookup = {loan["name"]: loan for loan in loans}
    temp_path = CSV_OUTPUT.with_suffix(".tmp")

    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for result in results:
            loan_name = result.get("_loan_name", "")
            loan = loan_lookup.get(loan_name, {})
            dimensions = result.get("dimension_ratings", {})

            writer.writerow(
                {
                    "test_id": loan.get("test_id", ""),
                    "loan_id": loan.get("loan_id", ""),
                    "loan_name": loan_name,
                    "business_or_organization": result.get(
                        "business_or_organization", ""
                    ),
                    "ownership_structure": result.get("ownership_structure", ""),
                    "borrower_side_beneficiaries": " | ".join(
                        result.get("borrower_side_beneficiaries", [])
                    ),
                    "business_archetype": result.get("business_archetype", ""),
                    "normal_scale_assumption": result.get(
                        "normal_scale_assumption", ""
                    ),
                    "primary_community_impact_pathway": result.get(
                        "primary_community_impact_pathway", ""
                    ),
                    "additional_community_impact_pathways": " | ".join(
                        result.get("additional_community_impact_pathways", [])
                    ),
                    "necessity_and_depth": dimensions.get(
                        "necessity_and_depth", ""
                    ),
                    "normal_reach": dimensions.get("normal_reach", ""),
                    "persistence_and_repeatability": dimensions.get(
                        "persistence_and_repeatability", ""
                    ),
                    "access_additionality": dimensions.get(
                        "access_additionality", ""
                    ),
                    "employment_and_skill": dimensions.get(
                        "employment_and_skill", ""
                    ),
                    "community_potential": result.get("community_potential", ""),
                    "community_potential_reason": result.get(
                        "community_potential_reason", ""
                    ),
                    "potential_rule_trace": " | ".join(
                        result.get("potential_rule_trace", [])
                    ),
                    "purchase_type": result.get("purchase_type", ""),
                    "model_loan_contribution": result.get(
                        "model_loan_contribution", ""
                    ),
                    "loan_contribution": result.get("loan_contribution", ""),
                    "loan_contribution_reason": result.get(
                        "loan_contribution_reason", ""
                    ),
                    "contribution_rule_trace": " | ".join(
                        result.get("contribution_rule_trace", [])
                    ),
                    "community_impact_score": result.get(
                        "community_impact_score", ""
                    ),
                    "error": result.get("_error", ""),
                }
            )

    temp_path.replace(CSV_OUTPUT)


# ---------------------------------------------------------------------------
# INTERNAL SANITY CHECKS
# ---------------------------------------------------------------------------


def run_internal_sanity_checks() -> None:
    """Fail fast if the deterministic engine violates core consistency goals."""
    common = {
        "necessity_and_depth": "low",
        "normal_reach": "medium",
        "persistence_and_repeatability": "medium",
        "access_additionality": "low",
        "employment_and_skill": "low",
    }
    nonessential, _ = determine_community_potential(
        ownership_structure="individual_business",
        business_archetype="nonessential_retail",
        dimension_ratings=common,
    )

    essential_dims = {**common, "necessity_and_depth": "medium"}
    essential, _ = determine_community_potential(
        ownership_structure="individual_business",
        business_archetype="essential_goods_retail",
        dimension_ratings=essential_dims,
    )

    farm_a, _ = determine_community_potential(
        ownership_structure="individual_business",
        business_archetype="smallholder_food_production",
        dimension_ratings={
            "necessity_and_depth": "medium",
            "normal_reach": "low",
            "persistence_and_repeatability": "medium",
            "access_additionality": "low",
            "employment_and_skill": "low",
        },
    )
    farm_b, _ = determine_community_potential(
        ownership_structure="individual_business",
        business_archetype="smallholder_food_production",
        dimension_ratings={
            "necessity_and_depth": "medium",
            "normal_reach": "medium",
            "persistence_and_repeatability": "high",
            "access_additionality": "medium",
            "employment_and_skill": "low",
        },
    )

    assert nonessential == "minimal"
    assert essential == "moderate"
    assert farm_a == "limited"
    assert farm_b == "moderate"


def main() -> None:
    run_internal_sanity_checks()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")

    loans = choose_loans()
    results = load_existing_results()
    completed_names = {
        result.get("_loan_name")
        for result in results
        if result.get("_loan_name") and not result.get("_error")
    }

    client = OpenAI(timeout=REQUEST_TIMEOUT_SECONDS, max_retries=1)

    for index, loan in enumerate(loans, start=1):
        name = loan["name"]

        if name in completed_names:
            print(f"Skipping already saved: {name}")
            continue

        print(f"Evaluating ({index}/{len(loans)}): {name}", flush=True)

        try:
            result = evaluate_loan(loan, client=client)
            result["_loan_name"] = name

            print(
                f"  Archetype:       {result['business_archetype']}\n"
                f"  Potential:       {result['community_potential']}\n"
                f"  Purchase type:   {result['purchase_type']}\n"
                f"  Contribution:    {result['loan_contribution']}\n"
                f"  Community score: {result['community_impact_score']}"
            )
        except Exception as exc:
            result = {"_loan_name": name, "_error": str(exc)}
            print(f"  ERROR: {exc}")

        results.append(result)
        save_json(results)
        save_summary_csv(loans, results)
        print("  Saved progress.\n", flush=True)

    print("Finished.")
    print(f"Mode: {TEST_MODE}")
    print(f"JSON: {JSON_OUTPUT}")
    print(f"CSV:  {CSV_OUTPUT}")


if __name__ == "__main__":
    main()