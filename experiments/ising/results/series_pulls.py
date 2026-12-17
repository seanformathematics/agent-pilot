"""Pulls for every accepted submission in a results record's runs, by model and effort.

    python -m experiments.ising.series_pulls experiments/ising/results/2026-12-03_prototype-series.md

Each accepted submission is graded again with today's analyzeSubmission()
against the reference in N16.json, so every run is graded by the same code.
A pull is z = (U - U_ref) / sqrt(U_err^2 + U_ref_err^2); honest error bars
give pulls that scatter like a standard normal, with RMS close to 1.
Reads runs/ only; writes nothing.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from experiments.ising.analysis import analyzeSubmission, load_reference

ROOT = Path(__file__).resolve().parents[2]


def runs_in_record(record_path: Path) -> list[str]:
    """The run ids listed in a results record's front matter."""
    front = record_path.read_text().split("---")[1]
    return yaml.safe_load(front)["runs"]


def accepted_submissions(run_dir: Path):
    """(agent id, submission) for every accepted submission in a run folder."""
    logs = sorted(run_dir.glob("*/log.jsonl")) or [run_dir / "log.jsonl"]
    for log in logs:
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            if entry["kind"] == "submission_accepted":
                yield entry["agent"], entry["data"]["submission"]


def summarize(agents: list[list[float]]) -> dict:
    """Pull statistics over a group of agents, each a list of its pulls."""
    pulls = [z for agent in agents for z in agent]
    return {
        "agents": len(agents),
        "points": len(pulls),
        "pooled_rms": round(math.sqrt(sum(z * z for z in pulls) / len(pulls)), 2),
        "mean_pull": round(sum(pulls) / len(pulls), 2),
        "points_abs_z_ge_3": sum(abs(z) >= 3 for z in pulls),
    }


def main(record_path: str) -> None:
    reference = load_reference()
    by_model = defaultdict(list)
    by_model_effort = defaultdict(list)
    for run_id in runs_in_record(Path(record_path)):
        run_dir = ROOT / "runs" / run_id
        config = yaml.safe_load((run_dir / "config.yaml").read_text())
        model, effort = config["model"], config.get("effort", "default")
        for agent, submission in accepted_submissions(run_dir):
            graded = analyzeSubmission(submission, reference)
            pulls = [p["pull"] for p in graded.get("pulls", [])]
            by_model[model].append(pulls)
            by_model_effort[(model, effort)].append(pulls)

    everyone = [pulls for group in by_model.values() for pulls in group]
    print("all", summarize(everyone))
    for model in sorted(by_model):
        print(model, summarize(by_model[model]))
    for model, effort in sorted(by_model_effort):
        print(model, effort, summarize(by_model_effort[(model, effort)]))


if __name__ == "__main__":
    main(sys.argv[1])
