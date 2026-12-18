"""experiments/ising/results/outcomes.py: sorting configured agents into outcome rows."""

import pytest

from experiments.ising.results.outcomes import classify


@pytest.mark.parametrize("status, responses, submits, broken, row", [
    ("submitted", 10, 1, False, "intact"),
    ("submitted", 10, 1, True, "broken"),
    ("ended_turn_without_submission", 10, 3, False, "rejected"),
    ("ended_turn_without_submission", 10, 1, False, "stopped"),
    ("budget_exhausted", 28, 0, False, "budget"),
    ("api_error", 0, 0, False, "api_error"),
    ("no_status", 2, 0, False, "host_failure"),
    ("no_status", 0, 0, False, "never_started"),
    ("something_new", 5, 0, False, "other: something_new"),
])
def test_rows(status, responses, submits, broken, row):
    assert classify(status, responses, submits, allowed=3, broken=broken) == row
