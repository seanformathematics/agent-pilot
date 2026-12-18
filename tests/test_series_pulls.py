"""experiments/ising/results/series_pulls.py: pooled pull statistics."""

import math

from experiments.ising.results.series_pulls import pull_with, summarize


def point(pull, run="r", agent="a"):
    return {"run": run, "agent": agent, "pull": pull}


def test_summarize_pools_points_not_agents():
    # One agent with three points, one with one: every point counts once.
    points = [point(1.0), point(-1.0), point(3.0), point(0.5, agent="b")]
    s = summarize(points)
    assert s["agents"] == 2 and s["points"] == 4
    assert s["pooled_rms"] == round(math.sqrt((1 + 1 + 9 + 0.25) / 4), 2)
    assert s["mean_pull"] == round(3.5 / 4, 2)
    assert s["points_abs_z_ge_3"] == 1
    assert s["within_1_sigma"] == 0.25


def test_pull_with_another_error_bar():
    p = {"U": 0.5003, "U_ref": 0.5, "U_ref_err": 0.0003}
    assert math.isclose(pull_with(p, 0.0004), 0.0003 / 0.0005)
    assert math.isclose(pull_with(p, 0.0), 1.0)
