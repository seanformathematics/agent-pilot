"""experiments/ising/results/leaks.py: marking calls from markup.py's rows."""

from experiments.ising.results.leaks import attempt_mark, pattern


def row(tool="submit_result", tier=None, issues=(), rejected=False):
    return {"tool": tool, "markup_tier": tier, "issues": list(issues), "rejected": rejected}


def test_attempt_marks():
    assert attempt_mark(row(tier="confirmed", issues=["markup"])) == "leaked"
    assert attempt_mark(row(tier="markup_only", issues=["markup"])) == "leaked"
    assert attempt_mark(row(issues=["empty_input"])) == "empty"
    assert attempt_mark(row()) == "clean"


def test_pattern():
    calls = [row("run_python", tier="confirmed", rejected=True), row("run_python"),
             row("run_python", issues=["missing"], rejected=True)]
    assert pattern(calls) == "L.r"
