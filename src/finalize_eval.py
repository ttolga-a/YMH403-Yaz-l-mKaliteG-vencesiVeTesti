"""Finalize quality evaluation with expert audit labels and 37-checkpoint recall."""

import json
from pathlib import Path
import re
from statistics import mean, stdev
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_PATH = PROJECT_ROOT / "data" / "reference_tests.json"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
REVIEW_SHEET_PATH = REPORTS_DIR / "manual_review_sheet.csv"
RUN_METRICS_PATH = REPORTS_DIR / "run_metrics.csv"

STRATEGIES = ("zero_shot", "few_shot", "structured_istqb")

# Audited Out-of-Scope Hallucinations (strategy, run, test_id) -> reason
HALLUCINATION_AUDIT: dict[tuple[str, int, str], str] = {
    ("few_shot", 1, "TC-009"): "Out-of-scope hallucination: includes 'Proceed to payment' step.",
    ("few_shot", 1, "TC-010"): "Out-of-scope hallucination: includes 'Proceed to payment' step.",
    ("few_shot", 1, "TC-011"): "Out-of-scope hallucination: includes 'Proceed to payment' step.",
    ("few_shot", 3, "TC-008"): "Out-of-scope hallucination: includes 'Proceed to payment' step.",
    ("few_shot", 3, "TC-009"): "Out-of-scope hallucination: includes 'Proceed to payment' step.",
    ("few_shot", 3, "TC-010"): "Out-of-scope hallucination: includes 'Proceed to payment' step.",
}

# Audited Technical / Logical / Executability Defects (strategy, run, test_id) -> reason
TECHNICAL_DEFECT_AUDIT: dict[tuple[str, int, str], str] = {
    ("zero_shot", 3, "TC-006"): (
        "State inaccuracy: expects confirmed seats to 'remain reserved' instead of becoming Booked."
    ),
    ("few_shot", 1, "TC-004"): (
        "REQ-03 logic error: selects A2 adjacent to Booked A1, which does not leave an isolated empty seat."
    ),
    ("few_shot", 2, "TC-004"): (
        "REQ-03 logic error: selects A2 and A3 adjacent to Booked A1 (0 empty seats), contradicting warning."
    ),
    ("few_shot", 3, "TC-004"): (
        "REQ-03 logic error: contradictory steps select A2 and A3 while claiming A1 (Booked) and A2 are empty."
    ),
    ("structured_istqb", 1, "TC-009"): (
        "REQ-03/REQ-02 executability error: step instructs selecting already-Booked seat A1."
    ),
    ("structured_istqb", 1, "TC-010"): (
        "REQ-03/REQ-02 executability error: step instructs selecting already-Booked seat A1."
    ),
    ("structured_istqb", 2, "TC-005"): (
        "REQ-02 spec mismatch: expects error popup message instead of disabled/unselectable Booked seat."
    ),
    ("structured_istqb", 2, "TC-006"): (
        "Severe REQ-03 logic error: positive test uses forbidden isolated seat setup (A1 booked, A2 empty, A3 selected) and expects proceeding."
    ),
    ("structured_istqb", 2, "TC-007"): (
        "REQ-03 executability error: step instructs selecting Booked seat A1 and empty seat A2."
    ),
    ("structured_istqb", 3, "TC-009"): (
        "REQ-03/REQ-02 executability error: step instructs selecting already-Booked seat A1."
    ),
    ("structured_istqb", 3, "TC-010"): (
        "REQ-03/REQ-02 executability error: step instructs selecting already-Booked seat A1."
    ),
}


def match_checkpoints_for_case(row: pd.Series) -> set[str]:
    """Return all gold-standard reference checkpoint IDs satisfied by a test case."""
    matched: set[str] = set()
    if not row["is_technically_accurate"]:
        return matched

    req_id = str(row["req_id"]).strip()
    t_type = str(row["test_type"]).strip()
    title = str(row["title"]).lower()
    preconditions = str(row["preconditions"]).lower()
    test_data = str(row["test_data"]).lower()
    steps = str(row["steps"]).lower()
    expected = str(row["expected_result"]).lower()
    # Strip numbered step prefixes like "1. " so step numbers don't falsely match numeric test values
    steps_clean = re.sub(r"(?:^|\|\s*)\d+\.\s*", " ", steps)
    text = f"{title} {preconditions} {test_data} {steps_clean} {expected}"
    input_text = f"{title} {preconditions} {test_data} {steps_clean}"

    if req_id == "REQ-01":
        if re.search(r"\b0\b|zero", f"{title} {test_data}"):
            matched.add("REF-01-1")
        if t_type == "positive" and re.search(r"\b1\b|minimum", f"{title} {test_data}") and not re.search(r"\b[67]\b", test_data):
            matched.add("REF-01-2")
        if t_type == "positive" and re.search(r"\b[2-5]\b", test_data):
            matched.add("REF-01-3")
        if t_type == "positive" and re.search(r"\b6\b", test_data):
            matched.add("REF-01-4")
        if re.search(r"\b7(th)?\b", f"{title} {test_data} {steps_clean}"):
            matched.add("REF-01-5")

    elif req_id == "REQ-02":
        if t_type == "positive" and "available" in text:
            matched.add("REF-02-1")
        if t_type != "positive" and "booked" in input_text:
            matched.add("REF-02-2")
        if t_type != "positive" and "reserved" in input_text:
            matched.add("REF-02-3")
        if t_type != "positive" and "out of order" in input_text:
            matched.add("REF-02-4")

    elif req_id == "REQ-03":
        if t_type == "positive":
            matched.add("REF-03-1")
        if re.search(r"\b(2|two)\s+empty\b", text):
            matched.add("REF-03-2")
        if t_type != "positive" and "booked" in input_text:
            matched.add("REF-03-3")
        if t_type != "positive" and "edge" in input_text:
            matched.add("REF-03-4")

    elif req_id == "REQ-04":
        if t_type == "positive":
            matched.add("REF-04-1")
        if re.search(r"10:00|10 minutes 00|10 minutes 0 seconds|exactly 10", input_text):
            matched.add("REF-04-2")
        if t_type != "positive":
            matched.add("REF-04-3")

    elif req_id == "REQ-05":
        if "general audience" in text:
            matched.add("REF-05-1")
        if "7+" in input_text and re.search(r"\b6\b", input_text):
            matched.add("REF-05-2")
        if "7+" in input_text and re.search(r"age[: ]+7|as 7|\b7\b", test_data) and not re.search(r"\b6\b", test_data):
            matched.add("REF-05-3")
        if "13+" in input_text and re.search(r"\b12\b", input_text):
            matched.add("REF-05-4")
        if "13+" in input_text and re.search(r"age[: ]+13|as 13", input_text):
            matched.add("REF-05-5")
        if "18+" in input_text and re.search(r"\b17\b", input_text):
            matched.add("REF-05-6")
        if "18+" in input_text and re.search(r"age[: ]+18|as 18", input_text):
            matched.add("REF-05-7")

    elif req_id == "REQ-06":
        if "regular" in input_text and "200" in expected:
            matched.add("REF-06-1")
        if re.search(r"\b18\d{6}\b", input_text) and "150" in expected:
            matched.add("REF-06-2")
        if re.search(r"\b26\d{6}\b", input_text) and "150" in expected:
            matched.add("REF-06-3")
        if re.search(r"\b17\d{6}\b", input_text):
            matched.add("REF-06-4")
        if re.search(r"\b27\d{6}\b", input_text):
            matched.add("REF-06-5")
        if re.search(r"(?<!\d)\d{7}(?!\d)", test_data + " " + steps):
            matched.add("REF-06-6")
        if re.search(r"(?<!\d)\d{9}(?!\d)", test_data + " " + steps):
            matched.add("REF-06-7")
        if "blank" in input_text or "non-numeric" in input_text:
            matched.add("REF-06-8")

    elif req_id == "REQ-07":
        if "student" not in input_text and "300" in expected:
            matched.add("REF-07-1")
        if "student" in input_text and "300" in expected:
            matched.add("REF-07-2")

    elif req_id == "REQ-08":
        if t_type == "positive":
            matched.add("REF-08-1")
        if t_type != "positive" and "email" in title:
            matched.add("REF-08-2")
        if t_type != "positive" and "phone" in title and re.search(r"\b(05\d{9}|[0-46-9]\d{9})\b", input_text):
            matched.add("REF-08-3")
        if t_type != "positive" and "phone" in title and re.search(r"\b5\d{8}\b|\b5\d{10}\b", input_text):
            matched.add("REF-08-4")

    return matched


def main() -> None:
    ref = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    all_ref_ids: set[str] = set()
    bva_ref_ids: set[str] = set()
    for req in ref["requirements"]:
        for sc in req["expected_scenarios"]:
            all_ref_ids.add(sc["ref_id"])
            if sc["test_type"] == "boundary":
                bva_ref_ids.add(sc["ref_id"])

    review_df = pd.read_csv(REVIEW_SHEET_PATH, keep_default_na=False)
    run_df = pd.read_csv(RUN_METRICS_PATH, keep_default_na=False)

    # Apply expert audit decisions
    tech_flags: list[bool] = []
    hall_flags: list[bool] = []
    notes_list: list[str] = []
    precond_flags: list[bool] = []

    for _, row in review_df.iterrows():
        key = (str(row["strategy"]), int(row["run"]), str(row["test_id"]))
        is_hall = key in HALLUCINATION_AUDIT
        is_tech_ok = key not in TECHNICAL_DEFECT_AUDIT

        row_notes: list[str] = []
        if is_hall:
            row_notes.append(HALLUCINATION_AUDIT[key])
        if not is_tech_ok:
            row_notes.append(TECHNICAL_DEFECT_AUDIT[key])

        tech_flags.append(is_tech_ok)
        hall_flags.append(is_hall)
        notes_list.append(" | ".join(row_notes))
        precond_flags.append(bool(str(row["preconditions"]).strip()))

    review_df["is_technically_accurate"] = tech_flags
    review_df["is_hallucination"] = hall_flags
    review_df["has_preconditions"] = precond_flags
    review_df["review_notes"] = notes_list

    # Compute checkpoint matches per row & per run
    matched_per_row: list[str] = []
    for _, row in review_df.iterrows():
        matched = sorted(match_checkpoints_for_case(row))
        matched_per_row.append("; ".join(matched))
    review_df["matched_ref_ids"] = matched_per_row

    # Save finalized review sheet
    review_df.to_csv(REVIEW_SHEET_PATH, index=False, encoding="utf-8-sig")

    # Compute per-run finalized metrics
    per_run_rows: list[dict[str, Any]] = []
    for _, r in run_df.iterrows():
        strategy = str(r["strategy"])
        run_idx = int(r["run"])
        sub = review_df[(review_df["strategy"] == strategy) & (review_df["run"] == run_idx)]
        total_tc = len(sub)

        matched_refs: set[str] = set()
        for cell in sub["matched_ref_ids"]:
            if cell:
                matched_refs.update(x.strip() for x in cell.split(";") if x.strip())

        matched_bva = matched_refs & bva_ref_ids
        tech_ok_count = int(sub["is_technically_accurate"].sum())
        hall_count = int(sub["is_hallucination"].sum())
        clean_count = int((sub["is_technically_accurate"] & (~sub["is_hallucination"])).sum())
        precond_count = int(sub["has_preconditions"].sum())

        per_run_rows.append(
            {
                "strategy": strategy,
                "run": run_idx,
                "test_case_count": total_tc,
                "req_coverage_pct": float(r["req_coverage_pct"]),
                "checkpoint_recall_count": len(matched_refs),
                "checkpoint_recall_pct": round(len(matched_refs) / len(all_ref_ids) * 100, 1),
                "bva_recall_count": len(matched_bva),
                "bva_recall_pct": round(len(matched_bva) / len(bva_ref_ids) * 100, 1),
                "boundary_label_pct": float(r["boundary_pct"]),
                "preconditions_filled_pct": round(precond_count / total_tc * 100, 1),
                "technical_accuracy_pct": round(tech_ok_count / total_tc * 100, 1),
                "hallucination_rate_pct": round(hall_count / total_tc * 100, 1),
                "fully_clean_rate_pct": round(clean_count / total_tc * 100, 1),
                "total_tokens": int(r["total_tokens"]),
                "latency_seconds": float(r["latency_seconds"]),
                "estimated_cost_usd": float(r["estimated_cost_usd"]),
            }
        )

    per_run_final_df = pd.DataFrame(per_run_rows)
    per_run_final_df.to_csv(
        REPORTS_DIR / "checkpoint_recall_per_run.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Aggregate final strategy comparison table
    summary_rows: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        sub_runs = per_run_final_df[per_run_final_df["strategy"] == strategy]
        sub_cases = review_df[review_df["strategy"] == strategy]
        counts = sub_runs["test_case_count"].tolist()
        avg_tc = mean(counts)
        std_tc = stdev(counts) if len(counts) > 1 else 0.0
        cv_tc = (std_tc / avg_tc * 100) if avg_tc else 0.0

        total_cases = len(sub_cases)
        tech_ok = int(sub_cases["is_technically_accurate"].sum())
        hall = int(sub_cases["is_hallucination"].sum())
        clean = int((sub_cases["is_technically_accurate"] & (~sub_cases["is_hallucination"])).sum())
        precond = int(sub_cases["has_preconditions"].sum())

        # Union of checkpoints captured across all 3 runs
        union_refs: set[str] = set()
        for cell in sub_cases["matched_ref_ids"]:
            if cell:
                union_refs.update(x.strip() for x in cell.split(";") if x.strip())

        summary_rows.append(
            {
                "strategy": strategy,
                "total_test_cases": total_cases,
                "avg_test_cases": round(avg_tc, 2),
                "repeatability_cv_pct": round(cv_tc, 1),
                "req_coverage_pct": round(sub_runs["req_coverage_pct"].mean(), 1),
                "avg_checkpoint_recall_pct": round(sub_runs["checkpoint_recall_pct"].mean(), 1),
                "union_checkpoint_recall_pct": round(len(union_refs) / len(all_ref_ids) * 100, 1),
                "avg_bva_recall_pct": round(sub_runs["bva_recall_pct"].mean(), 1),
                "boundary_label_pct": round(sub_runs["boundary_label_pct"].mean(), 1),
                "preconditions_filled_pct": round(precond / total_cases * 100, 1),
                "technical_accuracy_pct": round(tech_ok / total_cases * 100, 1),
                "hallucination_rate_pct": round(hall / total_cases * 100, 1),
                "fully_clean_rate_pct": round(clean / total_cases * 100, 1),
                "avg_tokens": round(sub_runs["total_tokens"].mean(), 1),
                "avg_latency_sec": round(sub_runs["latency_seconds"].mean(), 2),
                "total_cost_usd": round(sub_runs["estimated_cost_usd"].sum(), 5),
            }
        )

    final_summary_df = pd.DataFrame(summary_rows)
    final_summary_df.to_csv(
        REPORTS_DIR / "final_eval_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Identify checkpoints NEVER captured by ANY strategy across all 9 runs
    all_captured: set[str] = set()
    for cell in review_df["matched_ref_ids"]:
        if cell:
            all_captured.update(x.strip() for x in cell.split(";") if x.strip())
    never_captured = sorted(all_ref_ids - all_captured)

    print("\n=== FINAL EVALUATION SUMMARY (ALL QUALITY METRICS) ===")
    print(final_summary_df.to_string(index=False))

    print("\n=== PER-RUN CHECKPOINT RECALL & QUALITY ===")
    print(per_run_final_df.to_string(index=False))

    print(f"\n=== NEVER CAPTURED BY ANY RUN ({len(never_captured)} / {len(all_ref_ids)}) ===")
    print(", ".join(never_captured))


if __name__ == "__main__":
    main()
