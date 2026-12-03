"""Results records (tools/results.py): stubs, checks and the RESULTS.md index."""

import datetime
import json
import subprocess
from pathlib import Path

import pytest

from tools import results

ROOT = Path(__file__).resolve().parent.parent
TODAY = datetime.date(2026, 12, 3)

DESIGN = """# Toy design

## Analysis

#### Hypotheses

H-a: the sum is right.
  - one-sided test, p < 0.05.

#### Expected Results

Something.
"""


def add_run(repo: Path, run_id: str, design_text: str = DESIGN,
            design_path: str = "experiments/toy/design.md", experiment: str = "toy") -> None:
    """A run folder with its design.md copy, and its line in runs/index.jsonl."""
    folder = repo / "runs" / run_id
    folder.mkdir(parents=True)
    (folder / "design.md").write_text(design_text)
    with open(repo / "runs" / "index.jsonl", "a") as index:
        index.write(json.dumps({"run_id": run_id, "experiment": experiment, "design": design_path}) + "\n")


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "experiments" / "toy").mkdir(parents=True)
    add_run(tmp_path, "2026-12-01_toy_independent_001")
    add_run(tmp_path, "2026-12-02_toy_independent_001")
    return tmp_path


def test_stub_has_marker_runs_and_hypotheses_verbatim(repo):
    path = results.make_stub(repo, "first-test", ["runs/2026-12-02_toy_independent_001/",
                                                   "2026-12-01_toy_independent_001"], TODAY)
    assert path == repo / "experiments/toy/results/2026-12-03_first-test.md"
    front = results.read_front_matter(path)
    assert front["kind"] == "results"
    assert front["runs"] == ["2026-12-01_toy_independent_001", "2026-12-02_toy_independent_001"]
    assert front["preregistered"] is True and front["status"] == "draft"
    text = path.read_text()
    assert "H-a: the sum is right.\n  - one-sided test, p < 0.05." in text
    assert "Something." not in text  # stops at the next heading
    for section in ["1. Intention", "2. Hypothesis", "3. Results", "4. Deviations",
                    "5. Exploratory / Secondary Analysis", "6. Outlook"]:
        assert f"## {section}" in text


def test_stub_without_hypotheses_is_not_preregistered(tmp_path):
    add_run(tmp_path, "2026-12-01_toy_single_001", design_text="# Prototype\n\n## Question\n")
    path = results.make_stub(tmp_path, "prototype", ["2026-12-01_toy_single_001"], TODAY)
    assert results.read_front_matter(path)["preregistered"] is False
    assert "nothing was pre-registered" in path.read_text()


def test_stub_refuses_runs_whose_design_copies_differ(repo):
    add_run(repo, "2026-12-03_toy_independent_001", design_text=DESIGN + "\nEdited later.\n")
    with pytest.raises(ValueError, match="differ"):
        results.make_stub(repo, "mixed", ["2026-12-01_toy_independent_001", "2026-12-03_toy_independent_001"], TODAY)


def test_mixed_designs_allowed_only_without_hypotheses(tmp_path):
    proto = "# Prototype\n\n- Model and effort: {}\n"
    add_run(tmp_path, "2026-12-01_proto_a_single_001", proto.format("opus"), "experiments/proto/design.md", "proto_a")
    add_run(tmp_path, "2026-12-02_proto_b_single_001", proto.format("haiku"), "experiments/proto/design.md", "proto_b")
    runs = ["2026-12-01_proto_a_single_001", "2026-12-02_proto_b_single_001"]
    with pytest.raises(ValueError, match="different experiments"):
        results.make_stub(tmp_path, "series", runs, TODAY)
    path = results.make_stub(tmp_path, "series", runs, TODAY, mixed_designs=True)
    front = results.read_front_matter(path)
    assert front["experiment"] == "proto" and front["design_sha256"] == "mixed"
    assert front["preregistered"] is False
    assert "# proto: series" in path.read_text()
    assert "2026-12-01_proto_a_single_001" in path.read_text().split("## 3.")[0]
    assert results.check_records(tmp_path) == []


def test_mixed_designs_refused_for_preregistered_designs(repo):
    add_run(repo, "2026-12-03_toy_independent_001", design_text=DESIGN + "\nEdited later.\n")
    with pytest.raises(ValueError, match="Hypotheses"):
        results.make_stub(repo, "mixed", ["2026-12-01_toy_independent_001", "2026-12-03_toy_independent_001"],
                          TODAY, mixed_designs=True)


def test_stub_refuses_unknown_run_and_existing_file(repo):
    with pytest.raises(ValueError, match="not in runs/index.jsonl"):
        results.make_stub(repo, "x", ["2026-12-09_toy_independent_001"], TODAY)
    results.make_stub(repo, "x", ["2026-12-01_toy_independent_001"], TODAY)
    with pytest.raises(ValueError, match="already exists"):
        results.make_stub(repo, "x", ["2026-12-01_toy_independent_001"], TODAY)


def test_stub_refuses_bad_slug(repo):
    with pytest.raises(ValueError, match="slug"):
        results.make_stub(repo, "Not A Slug", ["2026-12-01_toy_independent_001"], TODAY)


def test_new_leaves_stub_and_index_uncommitted(repo):
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout
    git("init", "-q")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    assert results.main(["new", "first-test", "2026-12-01_toy_independent_001", "--no-pm"], repo=repo) == 0
    status = git("status", "--porcelain", "--untracked-files=all")
    assert "?? RESULTS.md" in status
    assert "?? experiments/toy/results/" in status
    assert git("rev-list", "--count", "HEAD").strip() == "1"


def test_index_lists_only_marked_records(repo):
    results.make_stub(repo, "first-test", ["2026-12-01_toy_independent_001"], TODAY)
    (repo / "experiments/toy/results/scratch.md").write_text("# notes, no front matter\n")
    text = results.render_index(repo)
    assert "[2026-12-03_first-test](experiments/toy/results/2026-12-03_first-test.md)" in text
    assert "scratch" not in text


def test_check_flags_bad_records(repo):
    path = results.make_stub(repo, "first-test", ["2026-12-01_toy_independent_001"], TODAY)
    assert results.check_records(repo) == []
    path.write_text(path.read_text().replace("status: draft", "status: done")
                    .replace("  - 2026-12-01_toy_independent_001", "  - 2026-12-09_toy_independent_001"))
    problems = results.check_records(repo)
    assert any("status must be" in p for p in problems)
    assert any("not in runs/index.jsonl" in p for p in problems)


def test_check_reports_stale_index(repo):
    results.write_index(repo)
    assert results.main(["check"], repo=repo) == 0
    results.make_stub(repo, "first-test", ["2026-12-01_toy_independent_001"], TODAY)
    assert results.main(["check"], repo=repo) == 1


def test_repo_results_records_are_valid_and_indexed():
    # The real repo: every record names real runs, and RESULTS.md is current.
    assert results.check_records(ROOT) == []
    assert (ROOT / "RESULTS.md").read_text() == results.render_index(ROOT)


def test_harness_never_imports_tools():
    for path in (ROOT / "harness").glob("*.py"):
        text = path.read_text()
        assert "import tools" not in text and "from tools" not in text, path
