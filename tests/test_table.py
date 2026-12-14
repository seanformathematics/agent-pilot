"""tools/table.py: tables of finished runs for notebooks.

Each test runs the real harness (fake model, fake sandbox) to make a run
folder, then reads it back as a table.
"""

from pathlib import Path

import pytest

from harness.logger import Logger
from harness.run import run_experiment
from harness.verify import verify
from tests.conftest import TOY_CONFIG, FakeClient, FakeSandbox, text_reply, tool_call
from tools.table import agents, checked_merge, run_ids, runs, submissions

INDEPENDENT_CONFIG = TOY_CONFIG.parent / "config_independent.yaml"

RUN_CODE = tool_call("run_python", {"purpose": "compute", "code": "print(1555)"})


def submit(total=1555):
    return tool_call("submit_result", {"total": total, "method_notes": "sum()"})


def make_run(tmp_path, responses, config=TOY_CONFIG) -> str:
    record = run_experiment(config, FakeClient(responses), Logger, sandbox_factory=FakeSandbox,
                            runs_dir=tmp_path / "runs", get_commit=lambda: "abc123",
                            commit_result=lambda run_dir, index_path, status: None, verifier=verify)
    return record["run_id"]


def points_config(tmp_path) -> Path:
    text = TOY_CONFIG.read_text()
    for old, new in [
        ("tests.fixtures.toy_sum.schemas:SumSubmission", "tests.fixtures.provenance_points:PointsSubmission"),
        ("sanity_checks: tests.fixtures.toy_sum.checks:check_submission\n", ""),
        ("analysis: tests.fixtures.toy_sum.analysis:analyze", "analysis: tests.fixtures.provenance_points:analyze"),
    ]:
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / "points.yaml"
    path.write_text(text)
    return path


def test_one_row_per_accepted_submission_with_its_fields_as_columns(tmp_path):
    run_id = make_run(tmp_path, [RUN_CODE, submit()])
    table = submissions(repo=tmp_path)
    assert len(table) == 1
    row = table.iloc[0]
    assert (row["run_id"], row["experiment"], row["topology"]) == (run_id, "toy_sum", "single")
    assert (row["total"], row["method_notes"], row["attempt"]) == (1555, "sum()", 1)


def test_independent_run_gives_a_row_per_agent(tmp_path):
    make_run(tmp_path, [RUN_CODE, submit(), RUN_CODE, submit(), RUN_CODE, submit()], config=INDEPENDENT_CONFIG)
    table = submissions(repo=tmp_path)
    assert len(table) == 3 and table["agent"].nunique() == 3
    assert set(table["topology"]) == {"independent"}


def test_explode_gives_a_row_per_point(tmp_path):
    points = [{"T": 1.5, "U": 0.6665, "U_err": 0.0001}, {"T": 2.0, "U": 0.5928, "U_err": 0.0003}]
    make_run(tmp_path, [RUN_CODE, tool_call("submit_result", {"points": points})], config=points_config(tmp_path))
    table = submissions(explode="points", repo=tmp_path)
    assert list(table["item"]) == [0, 1]
    assert list(table["T"]) == [1.5, 2.0] and list(table["U_err"]) == [0.0001, 0.0003]
    assert "points" not in table.columns


def test_agents_table_has_agents_that_never_submitted(tmp_path):
    make_run(tmp_path, [RUN_CODE, submit(), text_reply("I give up."), RUN_CODE, submit()], config=INDEPENDENT_CONFIG)
    table = agents(repo=tmp_path)
    assert len(table) == 3
    assert list(table["accepted"]) == [1, 0, 1]
    assert table["status"].iloc[0] == "submitted" and table["status"].iloc[1] != "submitted"


def test_runs_table_is_the_index(tmp_path):
    run_id = make_run(tmp_path, [RUN_CODE, submit()])
    table = runs(repo=tmp_path)
    assert list(table["run_id"]) == [run_id]
    assert table["status"].iloc[0] == "completed" and table["passed"].iloc[0] in (True, False)


def test_runs_can_be_chosen_by_id_folder_or_results_record(tmp_path):
    first = make_run(tmp_path, [RUN_CODE, submit()])
    second = make_run(tmp_path, [RUN_CODE, submit()])
    assert run_ids(repo=tmp_path) == [first, second]
    assert run_ids(first) == [first]
    assert run_ids([tmp_path / "runs" / second]) == [second]
    record = tmp_path / "record.md"
    record.write_text(f"---\nkind: results\nruns:\n  - {second}\n---\n\n# text\n")
    assert run_ids(record) == [second]
    assert list(submissions(record, repo=tmp_path)["run_id"]) == [second]


def test_a_column_name_used_twice_is_an_error():
    with pytest.raises(ValueError, match="used twice"):
        checked_merge({"agent": "a"}, {"agent": "b"})


def test_reading_writes_nothing(tmp_path):
    make_run(tmp_path, [RUN_CODE, submit()])
    before = sorted((p, p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))
    runs(repo=tmp_path), agents(repo=tmp_path), submissions(repo=tmp_path)
    assert sorted((p, p.stat().st_mtime_ns) for p in tmp_path.rglob("*")) == before
