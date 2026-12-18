"""Which version of the design each run of a results record ran under.

    python -m experiments.ising.results.design_history experiments/ising/results/2026-12-03_prototype-series.md

Source of the design.md hash table and the count of in-place edits in
section 4 of the prototype-series record. Reads runs/ and git only; writes
nothing.

Written by Claude (Opus 5.5) on 2026-12-18 at Sean's request. Before then the
table came from the stub tools/results.py wrote when the record was made,
which listed only the runs known at that time (14 of the final 17).

What is printed
---------------
- One row per distinct design.md copy in the record's run folders (the copy
  is what the run actually ran under), first 12 hex digits of its SHA-256,
  with the runs that used it, in order of first use.
- Edits seen by the runs: distinct versions minus one. Edits made between
  runs but undone before the next run would not show up here.
- For comparison, the commits that touched the design file between the
  first and the last run's commit (git log), which also counts edits no run
  ran under.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def front_matter(record_path: Path) -> dict:
    return yaml.safe_load(record_path.read_text().split("---")[1])


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def versions(run_ids: list[str]) -> dict[str, list[str]]:
    """{first 12 hex digits of design.md's SHA-256: runs that ran under it}, in order of first use."""
    groups = {}
    for run_id in sorted(run_ids):
        digest = hashlib.sha256((ROOT / "runs" / run_id / "design.md").read_bytes()).hexdigest()[:12]
        groups.setdefault(digest, []).append(run_id)
    return groups


def main(record_path: str) -> None:
    front = front_matter(Path(record_path))
    groups = versions(front["runs"])

    print("| design.md SHA-256 (first 12) | runs |")
    print("|---|---|")
    for digest, runs in groups.items():
        print(f"| {digest} | {', '.join(runs)} |")
    print(f"\n{len(front['runs'])} runs, {len(groups)} versions of the design: "
          f"{len(groups) - 1} edits seen by the runs")

    commits = sorted((ROOT / "runs" / r / "commit.txt").read_text().strip() for r in front["runs"])
    dated = sorted(commits, key=lambda c: git("show", "-s", "--format=%ct", c))
    first, last = dated[0], dated[-1]
    log = git("log", "--format=%h %ad %s", "--date=short", f"{first}^..{last}", "--", front["design"])
    print(f"\nCommits touching {front['design']} from the first run's commit to the last's:")
    print(log)
    print(f"({len(log.splitlines())} commits, merges included)")


if __name__ == "__main__":
    main(sys.argv[1])
