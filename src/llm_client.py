"""OpenAI API client wrapper with Structured Outputs and experiment metadata logging."""

from dataclasses import dataclass
from datetime import datetime, timezone
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.schemas import TestSuite


@dataclass
class GenerationResult:
    """Holds the validated test suite and experiment metadata from a single LLM call."""

    test_suite: TestSuite
    metadata: dict[str, Any]


class OpenAITestCaseClient:
    """Thin wrapper around the OpenAI SDK for structured test case generation."""

    def __init__(self, model: str | None = None, temperature: float = 0.3) -> None:
        load_dotenv()

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Please set it inside your .env file."
            )

        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key)

    def generate_test_suite(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> GenerationResult:
        """Send prompts to OpenAI using Structured Outputs and return validated TestSuite."""
        start_time = time.perf_counter()

        completion = self.client.chat.completions.parse(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=TestSuite,
        )

        latency_seconds = round(time.perf_counter() - start_time, 3)
        message = completion.choices[0].message

        if message.refusal:
            raise RuntimeError(f"Model refused the request: {message.refusal}")
        if message.parsed is None:
            raise RuntimeError("Model response could not be parsed into TestSuite.")

        usage = completion.usage
        metadata: dict[str, Any] = {
            "model": completion.model,
            "temperature": self.temperature,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "total_tokens": usage.total_tokens if usage else None,
            "latency_seconds": latency_seconds,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

        return GenerationResult(test_suite=message.parsed, metadata=metadata)
