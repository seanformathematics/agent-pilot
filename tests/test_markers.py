"""The Traceable marker is readable after the run and invisible to the agent."""

from typing import Annotated

import pytest
from pydantic import BaseModel, Field, ValidationError

from harness.markers import Traceable
from harness.tools import tool_definition


class Plain(BaseModel):
    U: float | None = Field(description="An estimate.")
    U_err: float | None = Field(gt=0, description="Its one-sigma error.")
    notes: str = Field(default="", description="Anything else.")


class Marked(BaseModel):
    U: Annotated[float | None, Traceable()] = Field(description="An estimate.")
    U_err: Annotated[float | None, Traceable()] = Field(gt=0, description="Its one-sigma error.")
    notes: str = Field(default="", description="Anything else.")


def test_traceable_marker_does_not_change_the_schema_the_agent_sees():
    # Only the model's class name differs, and it appears as the schema "title".
    plain = tool_definition("submit_result", "Submit.", Plain)
    marked = tool_definition("submit_result", "Submit.", Marked)
    plain["input_schema"].pop("title")
    marked["input_schema"].pop("title")
    assert plain == marked


def test_traceable_marker_is_readable_from_the_model():
    marked = {name for name, field in Marked.model_fields.items()
              if any(isinstance(m, Traceable) for m in field.metadata)}
    assert marked == {"U", "U_err"}


def test_marked_fields_validate_as_before():
    # The marker changes nothing about validation, e.g. U_err must still be > 0.
    assert Marked.model_validate({"U": 0.5, "U_err": 0.01}).U == 0.5
    for bad in [{"U": 0.5, "U_err": 0.0}, {"U": "x", "U_err": 0.01}]:
        with pytest.raises(ValidationError):
            Marked.model_validate(bad)
