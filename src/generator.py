"""End-to-end test case generation pipeline (SRS + Prompt -> OpenAI -> JSON & CSV)."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.llm_client import GenerationResult, OpenAITestCaseClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRS_PATH = PROJECT_ROOT / "data" / "srs.md"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
RAW_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "raw"
TABLE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tables"

AVAILABLE_STRATEGIES = ("zero_shot", "few_shot", "structured_istqb")


def load_srs(srs_path: Path = DEFAULT_SRS_PATH) -> str:
    """Read the SRS Markdown file from disk."""
    if not srs_path.exists():
        raise FileNotFoundError(f"SRS file not found: {srs_path}")
    return srs_path.read_text(encoding="utf-8").strip()


def load_prompt_template(strategy: str, srs_content: str) -> tuple[str, str]:
    """Load and parse a two-section (SYSTEM / USER) prompt template."""
    if strategy not in AVAILABLE_STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{strategy}'. Choose from: {AVAILABLE_STRATEGIES}"
        )

    prompt_path = PROMPTS_DIR / f"{strategy}.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")

    raw_text = prompt_path.read_text(encoding="utf-8")
    if "=== SYSTEM ===" not in raw_text or "=== USER ===" not in raw_text:
        raise ValueError(
            f"Prompt file '{prompt_path.name}' must contain '=== SYSTEM ===' and '=== USER ===' sections."
        )

    _, after_system = raw_text.split("=== SYSTEM ===", maxsplit=1)
    system_part, user_part = after_system.split("=== USER ===", maxsplit=1)

    system_prompt = system_part.strip()
    # Use .replace() instead of .format() so JSON braces in few_shot.txt are preserved safely
    user_prompt = user_part.strip().replace("{srs_content}", srs_content)
    return system_prompt, user_prompt


def save_run_outputs(
    strategy: str,
    run_index: int,
    result: GenerationResult,
) -> tuple[Path, Path]:
    """Persist raw JSON (with metadata) and tabular CSV outputs for a single run."""
    RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_stem = f"{strategy}_run{run_index}"
    json_path = RAW_OUTPUT_DIR / f"{file_stem}.json"
    csv_path = TABLE_OUTPUT_DIR / f"{file_stem}.csv"

    test_cases_dicts = [tc.model_dump() for tc in result.test_suite.test_cases]

    payload: dict[str, Any] = {
        "experiment": {
            "strategy": strategy,
            "run": run_index,
            "test_case_count": len(test_cases_dicts),
            **result.metadata,
        },
        "test_cases": test_cases_dicts,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rows = []
    for tc in test_cases_dicts:
        rows.append(
            {
                "test_id": tc["test_id"],
                "req_id": tc["req_id"],
                "title": tc["title"],
                "test_type": tc["test_type"],
                "preconditions": " | ".join(tc["preconditions"]),
                "test_data": tc["test_data"],
                "steps": " | ".join(
                    f"{idx}. {step}" for idx, step in enumerate(tc["steps"], start=1)
                ),
                "expected_result": tc["expected_result"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    return json_path, csv_path


def run_experiments(
    strategies: list[str],
    runs: int = 3,
    temperature: float = 0.3,
    srs_path: Path = DEFAULT_SRS_PATH,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Execute one or more prompt strategies across multiple runs."""
    srs_content = load_srs(srs_path)
    summary: list[dict[str, Any]] = []

    if dry_run:
        for strategy in strategies:
            system_prompt, user_prompt = load_prompt_template(strategy, srs_content)
            print(
                f"[DRY-RUN] {strategy:<18} | system={len(system_prompt):>4} chars "
                f"| user={len(user_prompt):>5} chars | runs={runs}"
            )
        return summary

    client = OpenAITestCaseClient(temperature=temperature)

    for strategy in strategies:
        system_prompt, user_prompt = load_prompt_template(strategy, srs_content)
        for run_idx in range(1, runs + 1):
            print(f"[{strategy} | run {run_idx}/{runs}] Calling {client.model}...")
            result = client.generate_test_suite(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            json_path, csv_path = save_run_outputs(strategy, run_idx, result)

            tc_count = len(result.test_suite.test_cases)
            tokens = result.metadata.get("total_tokens")
            latency = result.metadata.get("latency_seconds")
            print(
                f"  -> Saved {tc_count} test cases | {tokens} tokens | {latency}s "
                f"| {json_path.name}, {csv_path.name}"
            )
            summary.append(
                {
                    "strategy": strategy,
                    "run": run_idx,
                    "test_case_count": tc_count,
                    "total_tokens": tokens,
                    "latency_seconds": latency,
                    "json_path": str(json_path),
                    "csv_path": str(csv_path),
                }
            )

    return summary
