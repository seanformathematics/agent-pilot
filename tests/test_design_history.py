"""experiments/ising/results/design_history.py: grouping runs by their design.md copy."""

import hashlib

from experiments.ising.results import design_history


def test_versions_group_identical_copies_in_order(tmp_path, monkeypatch):
    for run, text in [("2026-01-01_a", "v1"), ("2026-01-02_b", "v2"), ("2026-01-03_c", "v1")]:
        (tmp_path / "runs" / run).mkdir(parents=True)
        (tmp_path / "runs" / run / "design.md").write_text(text)
    monkeypatch.setattr(design_history, "ROOT", tmp_path)
    groups = design_history.versions(["2026-01-03_c", "2026-01-01_a", "2026-01-02_b"])
    v1, v2 = (hashlib.sha256(t.encode()).hexdigest()[:12] for t in ("v1", "v2"))
    assert groups == {v1: ["2026-01-01_a", "2026-01-03_c"], v2: ["2026-01-02_b"]}
    assert list(groups) == [v1, v2]
