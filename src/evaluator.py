"""Automated evaluation engine for LLM-generated test cases (LLM Evals)."""

from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, stdev
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_PATH = PROJECT_ROOT / "data" / "reference_tests.json"
RAW_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "raw"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

STRATEGIES = ("zero_shot", "few_shot", "structured_istqb")

# gpt-4o-mini standard API pricing (USD per 1M tokens)
INPUT_COST_PER_M = 0.15
OUTPUT_COST_PER_M = 0.60


def load_reference(path: Path = REFERENCE_PATH) -> dict[str, Any]:
    """Load the gold-standard reference checklist and out-of-scope keywords."""
    return json.loads(path.read_text(encoding="utf-8"))


def find_out_of_scope_flags(
    test_case: dict[str, Any],
    keywords: list[str],
) -> list[str]:
    """Scan all text fields of a test case for out-of-scope keyword matches."""
    combined_text = " ".join(
        [
            test_case.get("title", ""),
            " ".join(test_case.get("preconditions", [])),
            test_case.get("test_data", ""),
            " ".join(test_case.get("steps", [])),
            test_case.get("expected_result", ""),
        ]
    ).lower()

    matched: list[str] = []
    for kw in keywords:
        pattern = r"\b" + re.escape(kw.lower()) + r"\b"
        if re.search(pattern, combined_text):
            matched.append(kw)
    return matched


def check_domain_rule_signals(test_case: dict[str, Any]) -> list[str]:
    """Flag potential domain-specific logic errors for human/rubric verification."""
    notes: list[str] = []
    req_id = test_case.get("req_id", "")
    test_type = test_case.get("test_type", "")
    test_data = test_case.get("test_data", "")
    expected = test_case.get("expected_result", "")
    full_text = f"{test_case.get('title', '')} {test_data} {expected}"

    # REQ-07 trap: VIP seat with Student ticket must stay 300 TRY (not 225 TRY)
    if req_id == "REQ-07" and re.search(r"\b225\b", expected):
        notes.append("CHECK_REQ07: Mentions 225 TRY (possible wrong VIP discount)")

    # REQ-06 trap: positive test using an 8-digit student ID with prefix outside 18-26
    if req_id == "REQ-06" and test_type == "positive":
        eight_digit_ids = re.findall(r"\b\d{8}\b", test_data + " " + " ".join(test_case.get("steps", [])))
        for sid in eight_digit_ids:
            prefix = int(sid[:2])
            if not (18 <= prefix <= 26):
                notes.append(f"CHECK_REQ06: Positive test uses student ID '{sid}' outside 18-26 prefix")

    # REQ-08 trap: positive test using phone starting with 0 or wrong digit length
    if req_id == "REQ-08" and test_type == "positive":
        if re.search(r"\b05\d{9}\b", full_text):
            notes.append("CHECK_REQ08: Positive test phone starts with leading 0")

    return notes


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def evaluate_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run automated evaluation across all saved experiment outputs."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ref = load_reference()

    valid_req_ids = [r["req_id"] for r in ref["requirements"]]
    valid_req_set = set(valid_req_ids)
    oos_keywords: list[str] = ref["out_of_scope_keywords"]

    run_records: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    rtm_counts: dict[str, dict[str, list[int]]] = {
        req_id: {s: [] for s in STRATEGIES} for req_id in valid_req_ids
    }
    strategy_req_sets: dict[str, list[set[str]]] = {s: [] for s in STRATEGIES}

    for strategy in STRATEGIES:
        raw_files = sorted(RAW_OUTPUT_DIR.glob(f"{strategy}_run*.json"))
        if not raw_files:
            continue

        for raw_file in raw_files:
            payload = json.loads(raw_file.read_text(encoding="utf-8"))
            exp = payload["experiment"]
            test_cases: list[dict[str, Any]] = payload["test_cases"]
            run_idx = exp["run"]
            total_tc = len(test_cases)

            covered_valid_reqs: set[str] = set()
            invalid_req_count = 0
            type_counts = {"positive": 0, "negative": 0, "boundary": 0}
            req_counts_in_run = {req_id: 0 for req_id in valid_req_ids}
            flagged_cases = 0
            rule_signal_cases = 0

            for tc in test_cases:
                req_id = tc.get("req_id", "").strip()
                if req_id in valid_req_set:
                    covered_valid_reqs.add(req_id)
                    req_counts_in_run[req_id] += 1
                else:
                    invalid_req_count += 1

                t_type = tc.get("test_type", "")
                if t_type in type_counts:
                    type_counts[t_type] += 1

                flags = find_out_of_scope_flags(tc, oos_keywords)
                if flags:
                    flagged_cases += 1

                rule_signals = check_domain_rule_signals(tc)
                if rule_signals:
                    rule_signal_cases += 1

                review_rows.append(
                    {
                        "strategy": strategy,
                        "run": run_idx,
                        "test_id": tc.get("test_id", ""),
                        "req_id": req_id,
                        "test_type": t_type,
                        "title": tc.get("title", ""),
                        "preconditions": " | ".join(tc.get("preconditions", [])),
                        "test_data": tc.get("test_data", ""),
                        "steps": " | ".join(
                            f"{i}. {s}" for i, s in enumerate(tc.get("steps", []), 1)
                        ),
                        "expected_result": tc.get("expected_result", ""),
                        "auto_hallucination_flags": "; ".join(flags),
                        "rule_check_signals": "; ".join(rule_signals),
                        "is_technically_accurate": "",
                        "is_hallucination": "",
                        "review_notes": "",
                    }
                )

            strategy_req_sets[strategy].append(covered_valid_reqs)
            for req_id in valid_req_ids:
                rtm_counts[req_id][strategy].append(req_counts_in_run[req_id])

            prompt_tokens = exp.get("prompt_tokens") or 0
            completion_tokens = exp.get("completion_tokens") or 0
            total_tokens = exp.get("total_tokens") or 0
            est_cost = (
                prompt_tokens * INPUT_COST_PER_M / 1_000_000
                + completion_tokens * OUTPUT_COST_PER_M / 1_000_000
            )

            run_records.append(
                {
                    "strategy": strategy,
                    "run": run_idx,
                    "test_case_count": total_tc,
                    "covered_reqs": len(covered_valid_reqs),
                    "req_coverage_pct": round(len(covered_valid_reqs) / len(valid_req_ids) * 100, 1),
                    "missing_reqs": ", ".join(sorted(valid_req_set - covered_valid_reqs)),
                    "invalid_req_ids": invalid_req_count,
                    "positive_count": type_counts["positive"],
                    "negative_count": type_counts["negative"],
                    "boundary_count": type_counts["boundary"],
                    "positive_pct": round(type_counts["positive"] / total_tc * 100, 1) if total_tc else 0.0,
                    "negative_pct": round(type_counts["negative"] / total_tc * 100, 1) if total_tc else 0.0,
                    "boundary_pct": round(type_counts["boundary"] / total_tc * 100, 1) if total_tc else 0.0,
                    "auto_flagged_cases": flagged_cases,
                    "auto_flagged_pct": round(flagged_cases / total_tc * 100, 1) if total_tc else 0.0,
                    "rule_signal_cases": rule_signal_cases,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "latency_seconds": exp.get("latency_seconds", 0.0),
                    "estimated_cost_usd": round(est_cost, 6),
                }
            )

    run_df = pd.DataFrame(run_records)

    # Aggregate strategy-level summary (including repeatability metrics)
    summary_records: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        sub = run_df[run_df["strategy"] == strategy]
        if sub.empty:
            continue

        counts = sub["test_case_count"].tolist()
        avg_tc = mean(counts)
        std_tc = stdev(counts) if len(counts) > 1 else 0.0
        cv_tc = (std_tc / avg_tc * 100) if avg_tc else 0.0

        req_sets = strategy_req_sets[strategy]
        pair_jaccards = [
            jaccard_similarity(a, b) for a, b in combinations(req_sets, 2)
        ]
        avg_jaccard = mean(pair_jaccards) * 100 if pair_jaccards else 100.0

        total_cases_strategy = int(sub["test_case_count"].sum())
        total_flagged_strategy = int(sub["auto_flagged_cases"].sum())

        summary_records.append(
            {
                "strategy": strategy,
                "runs": len(sub),
                "total_test_cases": total_cases_strategy,
                "avg_test_cases": round(avg_tc, 2),
                "std_test_cases": round(std_tc, 2),
                "cv_test_cases_pct": round(cv_tc, 1),
                "avg_req_coverage_pct": round(sub["req_coverage_pct"].mean(), 1),
                "req_jaccard_repeatability_pct": round(avg_jaccard, 1),
                "avg_positive_pct": round(sub["positive_pct"].mean(), 1),
                "avg_negative_pct": round(sub["negative_pct"].mean(), 1),
                "avg_boundary_pct": round(sub["boundary_pct"].mean(), 1),
                "total_auto_flagged": total_flagged_strategy,
                "auto_flagged_rate_pct": round(
                    total_flagged_strategy / total_cases_strategy * 100, 1
                )
                if total_cases_strategy
                else 0.0,
                "total_rule_signals": int(sub["rule_signal_cases"].sum()),
                "avg_total_tokens": round(sub["total_tokens"].mean(), 1),
                "avg_latency_sec": round(sub["latency_seconds"].mean(), 2),
                "total_cost_usd": round(sub["estimated_cost_usd"].sum(), 5),
            }
        )

    summary_df = pd.DataFrame(summary_records)

    # Build RTM Matrix (Requirement x Strategy)
    rtm_rows: list[dict[str, Any]] = []
    ref_map = {r["req_id"]: r for r in ref["requirements"]}
    for req_id in valid_req_ids:
        row: dict[str, Any] = {
            "req_id": req_id,
            "requirement_name": ref_map[req_id]["name"],
            "reference_checkpoints": len(ref_map[req_id]["expected_scenarios"]),
        }
        for strategy in STRATEGIES:
            vals = rtm_counts[req_id][strategy]
            row[f"{strategy}_avg_tests"] = round(mean(vals), 2) if vals else 0.0
            row[f"{strategy}_runs_covered"] = f"{sum(1 for v in vals if v > 0)}/{len(vals)}"
        rtm_rows.append(row)
    rtm_df = pd.DataFrame(rtm_rows)

    review_df = pd.DataFrame(review_rows)

    # Persist all reports
    run_df.to_csv(REPORTS_DIR / "run_metrics.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(REPORTS_DIR / "strategy_summary.csv", index=False, encoding="utf-8-sig")
    rtm_df.to_csv(REPORTS_DIR / "rtm_matrix.csv", index=False, encoding="utf-8-sig")
    review_df.to_csv(REPORTS_DIR / "manual_review_sheet.csv", index=False, encoding="utf-8-sig")

    return run_df, summary_df, rtm_df, review_df


def main() -> None:
    run_df, summary_df, rtm_df, review_df = evaluate_all()

    print("\n=== STRATEGY SUMMARY ===")
    print(summary_df.to_string(index=False))

    print("\n=== PER-RUN METRICS ===")
    cols = [
        "strategy",
        "run",
        "test_case_count",
        "req_coverage_pct",
        "missing_reqs",
        "positive_count",
        "negative_count",
        "boundary_count",
        "auto_flagged_cases",
        "rule_signal_cases",
    ]
    print(run_df[cols].to_string(index=False))

    print("\n=== RTM MATRIX (Avg Tests & Runs Covered per REQ) ===")
    print(rtm_df.to_string(index=False))

    flagged = review_df[
        (review_df["auto_hallucination_flags"] != "")
        | (review_df["rule_check_signals"] != "")
    ]
    print(f"\n=== AUTO-FLAGGED CASES FOR REVIEW ({len(flagged)} / {len(review_df)}) ===")
    if not flagged.empty:
        print(
            flagged[
                [
                    "strategy",
                    "run",
                    "test_id",
                    "req_id",
                    "title",
                    "auto_hallucination_flags",
                    "rule_check_signals",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
