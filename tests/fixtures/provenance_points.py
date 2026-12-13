"""A submission with a list of points, shaped like the Ising one, for the provenance tests.

U and U_err are marked Traceable; T is copied from the task, so it is not.
"""

from typing import Annotated

from pydantic import BaseModel, Field

from harness.markers import Traceable


class Point(BaseModel):
    T: float = Field(description="Temperature, as given in the task.")
    U: Annotated[float | None, Traceable()] = Field(description="Estimate, or null if not computed.")
    U_err: Annotated[float | None, Traceable()] = Field(default=None, gt=0, description="Its one-sigma error.")


class PointsSubmission(BaseModel):
    points: list[Point] = Field(min_length=1, description="One entry per temperature.")


class Unmarked(BaseModel):
    points: list[float] = Field(description="Nothing here is marked Traceable.")


def analyze(submissions: list[dict], agents: list[dict]) -> dict:
    """Grades nothing; the provenance tests only need a run folder."""
    graded = [item["agent_id"] for item in submissions]
    return {"estimate": None, "passed": bool(graded), "n_graded": len(graded), "graded": graded}
