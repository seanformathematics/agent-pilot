"""Submission model for the toy experiment."""

from typing import Annotated

from pydantic import BaseModel, Field

from harness.markers import Traceable


class SumSubmission(BaseModel):
    total: Annotated[int, Traceable()] = Field(description="The sum of the integers in the task.")
    method_notes: str = Field(description="One or two sentences on how the sum was computed and checked.")
