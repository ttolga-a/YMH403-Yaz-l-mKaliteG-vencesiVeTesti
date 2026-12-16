"""Test case data schemas (IEEE 829 / ISO 29119 compliant Pydantic models)."""

from typing import Literal
from pydantic import BaseModel, Field


class TestCase(BaseModel):
    """Represents a single functional test case."""

    test_id: str = Field(
        ...,
        description="Unique test case identifier (e.g., TC-001, TC-002).",
    )
    req_id: str = Field(
        ...,
        description="Associated requirement ID from the SRS (e.g., REQ-01 through REQ-08).",
    )
    title: str = Field(
        ...,
        description="Short, descriptive title summarizing the test scenario.",
    )
    test_type: Literal["positive", "negative", "boundary"] = Field(
        ...,
        description="Category of the test case: 'positive', 'negative', or 'boundary'.",
    )
    preconditions: list[str] = Field(
        ...,
        description="List of preconditions required before executing the test.",
    )
    test_data: str = Field(
        ...,
        description="Concrete input data values used for the test (e.g., 'Seat count: 7, Age: 17').",
    )
    steps: list[str] = Field(
        ...,
        description="Ordered list of step-by-step actions to execute the test.",
    )
    expected_result: str = Field(
        ...,
        description="Specific, observable expected system behavior or outcome.",
    )


class TestSuite(BaseModel):
    """Root container holding all test cases generated in a single LLM run."""

    test_cases: list[TestCase] = Field(
        ...,
        description="List of functional test cases generated from the SRS document.",
    )
