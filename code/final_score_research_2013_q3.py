"""Score the Q3 2013 research sample without changing production KivaScore.

Primary safeguards:
- Uses the historical (no-later-than-2013) SPID vulnerability module.
- Removes all description fields before any component receives a loan.
- Exposes only impact-relevant fields to component modules, preventing outcome
  status, realized funding, actual defaults, and predicted risk from leaking
  into the impact assessment.
- Saves after every component and resumes completed work on the next run.

First run (five-loan smoke test):
    python3 final_score_research_2013_q3.py

After checking the output, continue through all 300:
    python3 final_score_research_2013_q3.py --all
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Final

import pandas as pd
from openai import OpenAI


INPUT_CSV = Path("kiva_study_sample_300_2013_q3_with_risk.csv")

IMMEDIATE_MODULE_PATH = Path("test_immediate_impact.py")
FUTURE_MODULE_PATH = Path("future_impact.py")
COMMUNITY_MODULE_PATH = Path("community_impact_test.py")
VULNERABILITY_MODULE_PATH = Path(
    "vulnerability_spid_local_research_2013.py"
)

OUTPUT_JSON = Path("kiva_study_impact_2013_q3.json")
OUTPUT_CSV = Path("kiva_study_impact_2013_q3.csv")

COMPONENT_WEIGHTS: Final[dict[str, float]] = {
    "immediate": 0.25,
    "future": 0.20,
    "community": 0.20,
    "vulnerability": 0.35,
}

DEFAULT_SMOKE_TEST_SIZE = 5
MAX_PARALLEL_COMPONENTS = 4
DEFAULT_TIMEOUT_SECONDS = 180.0

# Only these fields may reach an impact component. In particular, historical
# status, funding outcome, actual default, days to fund, and model risk are not
# included here.
SAFE_IMPACT_FIELDS: Final[tuple[str, ...]] = (
    "test_id",
    "loan_id",
    "loan_name",
    "name",
    "description",
    "description_original",
    "loan_description",
    "loan_use",
    "sector",
    "activity",
    "country",
    "town",
    "latitude",
    "longitude",
    "borrower_count",
    "female_count",
    "male_count",
    "female_percent",
    "male_percent",
    "repayment_term",
)

DESCRIPTION_FIELDS: Final[tuple[str, ...]] = (
    "description",
    "description_original",
    "loan_description",
)

_save_lock = threading.Lock()
_source_by_test_id: dict[str, dict[str, Any]] = {}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Zero-based first row (default: 0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SMOKE_TEST_SIZE,
        help="Rows to process (default: 5 for the smoke test).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process every row from --start, resuming saved results.",
    )
    return parser.parse_args()


def load_python_module(module_name: str, path: Path) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(f"Component file not found: {path}")
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"Could not load Python module from {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    return module


def load_component_modules() -> dict[str, ModuleType]:
    modules = {
        "immediate": load_python_module(
            "research_immediate_component", IMMEDIATE_MODULE_PATH
        ),
        "future": load_python_module(
            "research_future_component", FUTURE_MODULE_PATH
        ),
        "community": load_python_module(
            "research_community_component", COMMUNITY_MODULE_PATH
        ),
        "vulnerability": load_python_module(
            "research_vulnerability_2013_component",
            VULNERABILITY_MODULE_PATH,
        ),
    }
    required = {
        "immediate": "score_row",
        "future": "research_future_impact",
        "community": "evaluate_loan",
        "vulnerability": "evaluate_loan",
    }
    for component, function_name in required.items():
        if not hasattr(modules[component], function_name):
            raise AttributeError(
                f"{component} module lacks {function_name}()."
            )
    return modules


def clean_value(value: Any) -> Any:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def json_safe_row(row: pd.Series) -> dict[str, Any]:
    return {str(key): clean_value(value) for key, value in row.items()}


def normalize_identifier(value: Any) -> int | str:
    value = clean_value(value)
    if value == "":
        return ""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return str(value)


def prepare_input(
    start: int,
    limit: int | None,
) -> list[tuple[pd.Series, dict[str, Any], dict[str, Any]]]:
    global _source_by_test_id

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")

    frame = pd.read_csv(INPUT_CSV, low_memory=False)
    if "loan_id" not in frame.columns:
        raise ValueError("Input CSV must contain loan_id.")

    if "test_id" not in frame.columns:
        frame.insert(
            0,
            "test_id",
            [f"Q3-2013-{number:03d}" for number in range(1, len(frame) + 1)],
        )
    else:
        missing_id = frame["test_id"].isna() | frame["test_id"].astype(str).str.strip().eq("")
        for index in frame.index[missing_id]:
            frame.at[index, "test_id"] = f"Q3-2013-{index + 1:03d}"

    if "loan_name" not in frame.columns:
        frame["loan_name"] = frame.get("name", "")
    if "name" not in frame.columns:
        frame["name"] = frame["loan_name"]

    _source_by_test_id = {
        str(row["test_id"]): json_safe_row(row)
        for _, row in frame.iterrows()
    }

    stop = len(frame) if limit is None else min(len(frame), start + limit)
    selected = frame.iloc[start:stop].copy()

    # Apply the description exclusion before constructing either the immediate
    # row or the shared loan dictionary.
    for column in DESCRIPTION_FIELDS:
        selected[column] = ""

    prepared: list[tuple[pd.Series, dict[str, Any], dict[str, Any]]] = []
    for _, original_row in selected.iterrows():
        safe_values = {
            field: clean_value(original_row.get(field, ""))
            for field in SAFE_IMPACT_FIELDS
        }
        for field in DESCRIPTION_FIELDS:
            safe_values[field] = ""

        safe_row = pd.Series(safe_values)
        loan = dict(safe_values)
        loan["loan_id"] = normalize_identifier(loan["loan_id"])
        loan["name"] = str(loan.get("loan_name") or loan.get("name") or "")
        loan["description"] = ""

        if any(str(loan.get(field, "")).strip() for field in DESCRIPTION_FIELDS):
            raise AssertionError("A description reached the research input.")

        prepared.append((safe_row, loan, json_safe_row(original_row)))

    return prepared


def run_immediate(module: ModuleType, row: pd.Series) -> dict[str, Any]:
    result = module.score_row(
        OpenAI(timeout=DEFAULT_TIMEOUT_SECONDS, max_retries=1), row
    )
    error = str(result.get("model_error", "") or "")
    if error:
        raise RuntimeError(error)
    if result.get("section_1_score", "") == "":
        raise RuntimeError("Immediate component returned no score.")
    return result


def run_future(module: ModuleType, loan: dict[str, Any]) -> dict[str, Any]:
    result = module.research_future_impact(
        loan,
        client=OpenAI(timeout=DEFAULT_TIMEOUT_SECONDS, max_retries=1),
    )
    if "future_impact_score" not in result:
        raise RuntimeError("Future component returned no score.")
    return result


def run_community(module: ModuleType, loan: dict[str, Any]) -> dict[str, Any]:
    result = module.evaluate_loan(
        loan,
        client=OpenAI(timeout=DEFAULT_TIMEOUT_SECONDS, max_retries=1),
    )
    if "community_impact_score" not in result:
        raise RuntimeError("Community component returned no score.")
    return result


def run_vulnerability(
    module: ModuleType,
    loan: dict[str, Any],
    area_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    # This component is deterministic and performs no OpenAI call.
    result = module.evaluate_loan(
        loan,
        client=None,
        area_cache=area_cache,
    )
    if "final_vulnerability_score" not in result:
        raise RuntimeError("Vulnerability component returned no score.")
    return result


def component_score(component: str, result: dict[str, Any]) -> float:
    fields = {
        "immediate": "section_1_score",
        "future": "future_impact_score",
        "community": "community_impact_score",
        "vulnerability": "final_vulnerability_score",
    }
    value = float(result[fields[component]])
    if not 0.0 <= value <= 5.0:
        raise ValueError(f"{component} score {value} is outside 0-5.")
    return value


def calculate_final_score(
    component_results: dict[str, dict[str, Any]],
) -> tuple[float, dict[str, float]]:
    contributions = {
        component: round(
            component_score(component, component_results[component]) * weight,
            4,
        )
        for component, weight in COMPONENT_WEIGHTS.items()
    }
    return round(sum(contributions.values()), 2), contributions


def rescale_impact_score(
    raw_score: float,
    low_anchor: float = 2.2,
    high_anchor: float = 4.4,
) -> float:
    scaled = 1.0 + 4.0 * (
        (raw_score - low_anchor) / (high_anchor - low_anchor)
    )
    return round(max(1.0, min(5.0, scaled)), 2)


def final_label_from_score(score: float) -> str:
    if score < 1.0:
        return "minimal"
    if score < 2.0:
        return "limited"
    if score < 3.25:
        return "moderate"
    if score < 4.5:
        return "substantial"
    return "very_high"


def load_existing_results() -> list[dict[str, Any]]:
    if not OUTPUT_JSON.exists():
        return []
    try:
        with OUTPUT_JSON.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def upsert_result(
    results: list[dict[str, Any]], updated: dict[str, Any]
) -> None:
    test_id = str(updated["test_id"])
    for index, existing in enumerate(results):
        if str(existing.get("test_id")) == test_id:
            results[index] = updated
            return
    results.append(updated)


def flatten_for_csv(result: dict[str, Any]) -> dict[str, Any]:
    test_id = str(result.get("test_id", ""))
    row = dict(_source_by_test_id.get(test_id, {}))
    components = result.get("components", {})
    scores = result.get("component_scores", {})
    errors = result.get("component_errors", {})
    times = result.get("component_times_seconds", {})
    contributions = result.get("weighted_contributions", {})

    vulnerability = components.get("vulnerability", {})
    area = vulnerability.get("area_assessment", {})
    resolved = area.get("resolved_geography", {})

    row.update({
        "test_id": result.get("test_id", ""),
        "loan_id": result.get("loan_id", ""),
        "description_excluded_from_scoring": True,
        "immediate_score": scores.get("immediate", ""),
        "future_score": scores.get("future", ""),
        "community_score": scores.get("community", ""),
        "vulnerability_score": scores.get("vulnerability", ""),
        "raw_final_impact_score": result.get("raw_final_score", ""),
        "final_impact_score": result.get("final_score", ""),
        "final_impact_label": result.get("final_label", ""),
        "spid_poverty_rate": area.get("poverty_rate", ""),
        "spid_poverty_data_year": area.get("poverty_data_year", ""),
        "spid_lookup_method": area.get("poverty_lookup_method", ""),
        "spid_region": resolved.get("province_or_region", ""),
        "spid_evidence_confidence": area.get("evidence_confidence", ""),
        "immediate_contribution": contributions.get("immediate", ""),
        "future_contribution": contributions.get("future", ""),
        "community_contribution": contributions.get("community", ""),
        "vulnerability_contribution": contributions.get("vulnerability", ""),
        "immediate_seconds": times.get("immediate", ""),
        "future_seconds": times.get("future", ""),
        "community_seconds": times.get("community", ""),
        "vulnerability_seconds": times.get("vulnerability", ""),
        "immediate_web_searches": result.get(
            "component_web_searches", {}
        ).get("immediate", 0),
        "future_web_searches": result.get(
            "component_web_searches", {}
        ).get("future", 0),
        "community_web_searches": result.get(
            "component_web_searches", {}
        ).get("community", 0),
        "vulnerability_web_searches": result.get(
            "component_web_searches", {}
        ).get("vulnerability", 0),
        "total_web_searches": result.get("total_web_searches", 0),
        "all_components_complete": result.get("all_components_complete", False),
        "immediate_error": errors.get("immediate", ""),
        "future_error": errors.get("future", ""),
        "community_error": errors.get("community", ""),
        "vulnerability_error": errors.get("vulnerability", ""),
    })
    return row


def save_all(results: list[dict[str, Any]]) -> None:
    with _save_lock:
        json_temporary = OUTPUT_JSON.with_suffix(".tmp")
        with json_temporary.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)
        json_temporary.replace(OUTPUT_JSON)

        ordered = sorted(results, key=lambda item: str(item.get("test_id", "")))
        csv_temporary = OUTPUT_CSV.with_suffix(".tmp")
        pd.DataFrame([flatten_for_csv(item) for item in ordered]).to_csv(
            csv_temporary, index=False
        )
        csv_temporary.replace(OUTPUT_CSV)


def extract_web_search_count(result: dict[str, Any]) -> int:
    for field in (
        "_web_search_calls",
        "web_search_calls",
        "_web_search_events",
        "web_search_events",
    ):
        try:
            return int(result.get(field, 0) or 0)
        except (TypeError, ValueError):
            continue
    return 0


def run_timed_component(
    component: str,
    job: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = job()
    except Exception as exc:
        elapsed = round(time.perf_counter() - started, 3)
        raise RuntimeError(
            f"{component} failed after {elapsed}s: {type(exc).__name__}: {exc}"
        ) from exc
    return {
        "result": result,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "web_search_count": extract_web_search_count(result),
    }


def evaluate_one_loan(
    row: pd.Series,
    loan: dict[str, Any],
    modules: dict[str, ModuleType],
    existing: dict[str, Any] | None,
    all_results: list[dict[str, Any]],
    area_cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    record = existing or {
        "test_id": loan["test_id"],
        "loan_id": loan["loan_id"],
        "loan_name": loan["name"],
        "country": loan["country"],
        "town": loan["town"],
        "description_excluded_from_scoring": True,
        "vulnerability_data_cutoff": 2013,
        "components": {},
        "component_errors": {},
    }
    for field in (
        "components",
        "component_errors",
        "component_times_seconds",
        "component_web_searches",
        "component_scores",
    ):
        record.setdefault(field, {})

    jobs: dict[str, Callable[[], dict[str, Any]]] = {
        "immediate": lambda: run_immediate(modules["immediate"], row),
        "future": lambda: run_future(modules["future"], loan),
        "community": lambda: run_community(modules["community"], loan),
        "vulnerability": lambda: run_vulnerability(
            modules["vulnerability"], loan, area_cache
        ),
    }
    pending = {
        component: job
        for component, job in jobs.items()
        if component not in record["components"]
    }
    started = time.perf_counter()

    if pending:
        with ThreadPoolExecutor(
            max_workers=min(MAX_PARALLEL_COMPONENTS, len(pending))
        ) as executor:
            future_to_component = {
                executor.submit(run_timed_component, component, job): component
                for component, job in pending.items()
            }
            for future in as_completed(future_to_component):
                component = future_to_component[future]
                try:
                    timed = future.result()
                    component_result = timed["result"]
                    score = component_score(component, component_result)
                    record["components"][component] = component_result
                    record["component_scores"][component] = round(score, 4)
                    record["component_times_seconds"][component] = timed[
                        "elapsed_seconds"
                    ]
                    record["component_web_searches"][component] = timed[
                        "web_search_count"
                    ]
                    record["component_errors"].pop(component, None)
                    print(
                        f"    {component}: {score:.2f} | "
                        f"{timed['elapsed_seconds']:.2f}s",
                        flush=True,
                    )
                except Exception as exc:
                    record["component_errors"][component] = str(exc)
                    print(f"    {component} ERROR: {exc}", flush=True)
                upsert_result(all_results, record)
                save_all(all_results)

    record["total_elapsed_seconds"] = round(
        time.perf_counter() - started, 3
    )
    record["total_web_searches"] = sum(
        int(value) for value in record["component_web_searches"].values()
    )
    complete = all(
        component in record["components"] for component in COMPONENT_WEIGHTS
    )
    record["all_components_complete"] = complete

    if complete:
        raw_score, contributions = calculate_final_score(record["components"])
        record["weighted_contributions"] = contributions
        record["raw_final_score"] = raw_score
        record["final_score"] = rescale_impact_score(raw_score)
        record["final_label"] = final_label_from_score(record["final_score"])
    else:
        record["weighted_contributions"] = {}
        record["raw_final_score"] = None
        record["final_score"] = None
        record["final_label"] = ""

    upsert_result(all_results, record)
    save_all(all_results)
    return record


def main() -> None:
    args = parse_arguments()
    if args.start < 0 or args.limit < 1:
        raise ValueError("--start must be >= 0 and --limit must be >= 1.")
    if abs(sum(COMPONENT_WEIGHTS.values()) - 1.0) > 1e-9:
        raise ValueError("Component weights must sum to 1.0.")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")

    modules = load_component_modules()
    vulnerability_module = modules["vulnerability"]
    if hasattr(vulnerability_module, "warm_spid_cache"):
        print("Loading historical SPID data...", flush=True)
        vulnerability_module.warm_spid_cache()

    rows = prepare_input(args.start, None if args.all else args.limit)
    results = load_existing_results()
    existing_lookup = {
        str(item.get("test_id")): item
        for item in results
        if item.get("test_id") is not None
    }
    area_cache: dict[str, dict[str, Any]] = {}

    print(
        f"Scoring {len(rows)} loans; all descriptions are excluded.",
        flush=True,
    )
    for position, (row, loan, _) in enumerate(rows, start=1):
        print(
            f"Evaluating ({position}/{len(rows)}): "
            f"loan {loan['loan_id']} — {loan['name']}",
            flush=True,
        )
        result = evaluate_one_loan(
            row,
            loan,
            modules,
            existing_lookup.get(str(loan["test_id"])),
            results,
            area_cache,
        )
        existing_lookup[str(loan["test_id"])] = result
        if result["all_components_complete"]:
            print(
                f"  Final impact: {result['final_score']}/5 "
                f"({result['final_label']})\n",
                flush=True,
            )
        else:
            print(
                f"  Incomplete; rerun to retry: "
                f"{sorted(result['component_errors'])}\n",
                flush=True,
            )

    selected_ids = {str(loan["test_id"]) for _, loan, _ in rows}
    complete_count = sum(
        bool(item.get("all_components_complete"))
        for item in results
        if str(item.get("test_id")) in selected_ids
    )
    print(f"Finished. Complete selected loans: {complete_count}/{len(rows)}")
    print(f"JSON: {OUTPUT_JSON}")
    print(f"CSV:  {OUTPUT_CSV}")
    if not args.all and args.start == 0 and args.limit == DEFAULT_SMOKE_TEST_SIZE:
        print("If the smoke test looks correct, continue with: ")
        print("python3 final_score_research_2013_q3.py --all")


if __name__ == "__main__":
    main()
