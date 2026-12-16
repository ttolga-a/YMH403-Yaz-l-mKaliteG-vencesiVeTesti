"""CLI entry point for running LLM-based test case generation experiments."""

import argparse

from src.generator import AVAILABLE_STRATEGIES, run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate structured functional test cases from SRS using OpenAI LLMs."
    )
    parser.add_argument(
        "--strategy",
        choices=[*AVAILABLE_STRATEGIES, "all"],
        default="all",
        help="Prompt engineering strategy to execute (default: all).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of repeated runs per strategy for repeatability evaluation (default: 3).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature for OpenAI API calls (default: 0.3).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate SRS and prompt templates without calling the OpenAI API.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    strategies = (
        list(AVAILABLE_STRATEGIES) if args.strategy == "all" else [args.strategy]
    )

    run_experiments(
        strategies=strategies,
        runs=args.runs,
        temperature=args.temperature,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
