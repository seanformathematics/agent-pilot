"""Results records: one Markdown file per finished design, and the RESULTS.md index.

A results record says what one design set out to test, over an explicit list
of runs, and what came out. It lives at

    experiments/<name>/results/YYYY-MM-DD_<slug>.md

and starts with YAML front matter whose first line is `kind: results` (the
marker the index looks for). Sean writes the record; this module only makes
the blank stub and keeps the index current.

    python -m tools.results new <slug> <run> [<run> ...]   make a stub, refresh RESULTS.md, add a pm card
    python -m tools.results index                          regenerate RESULTS.md
    python -m tools.results check                          report problems; exit 1 if any

`new` never commits. The harness refuses to start a run on an uncommitted
tree, so a fresh stub must be looked at and committed before the next run.

This module is not part of the harness: the harness never imports it, and it
never writes into runs/.
"""

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().parent / "templates" / "results.md"
REQUIRED_FIELDS = ["kind", "experiment", "design", "design_sha256", "preregistered", "created", "status", "runs"]
STATUSES = ["draft", "final"]
SLUG = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


# ---------- reading what already exists ----------

def load_run_index(repo: Path) -> dict:
    """runs/index.jsonl as {run_id: entry}."""
    entries = {}
    path = repo / "runs" / "index.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                entries[entry["run_id"]] = entry
    return entries


def hypotheses_section(design_text: str) -> str | None:
    """The body of the design's `#### Hypotheses` section, or None if it has none.

    The section runs from that heading to the next heading of any level."""
    lines = design_text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower() == "#### hypotheses":
            body = []
            for later in lines[i + 1:]:
                if later.startswith("#"):
                    break
                body.append(later)
            return "\n".join(body).strip("\n")
    return None


def read_front_matter(path: Path) -> dict | None:
    """The YAML block between the opening `---` lines, or None if the file has none."""
    text = path.read_text()
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end == -1:
        return None
    data = yaml.safe_load(text[4:end])
    return data if isinstance(data, dict) else None


def find_records(repo: Path) -> list[tuple[Path, dict]]:
    """Every experiments/*/results/*.md whose front matter says kind: results."""
    records = []
    for path in sorted(repo.glob("experiments/*/results/*.md")):
        front = read_front_matter(path)
        if front and front.get("kind") == "results":
            records.append((path, front))
    return records


# ---------- making a stub ----------

def run_id_from_arg(arg: str) -> str:
    """Accept `runs/<id>`, `runs/<id>/` or a bare `<id>` (so shell globs work)."""
    return Path(arg.rstrip("/")).name


def make_stub(repo: Path, slug: str, run_args: list[str], today: datetime.date,
              mixed_designs: bool = False) -> Path:
    """Write a blank results record for these runs and return its path.

    Refuses (ValueError) unless every run is in runs/index.jsonl, all ran
    under the same design file, and their design.md copies are identical.

    With mixed_designs, the copies may differ (a design edited in place
    between exploratory runs), but only if none of them has a Hypotheses
    section: a pre-registered record always covers exactly one design."""
    if not SLUG.match(slug):
        raise ValueError(f"slug {slug!r} must be lowercase words joined by hyphens, e.g. v2-full-feedback")
    run_ids = sorted(set(run_id_from_arg(a) for a in run_args))
    if not run_ids:
        raise ValueError("name at least one run")

    index = load_run_index(repo)
    missing = [r for r in run_ids if r not in index]
    if missing:
        raise ValueError(f"not in runs/index.jsonl: {missing} (a run folder with no index line "
                         f"never finished; leave it out)")

    designs = sorted(set(index[r]["design"] for r in run_ids))
    if len(designs) != 1:
        raise ValueError(f"runs come from different design files: {designs}")
    design = designs[0]
    if not design.startswith("experiments/"):
        raise ValueError(f"design {design} is not under experiments/")
    experiments = sorted(set(index[r]["experiment"] for r in run_ids))
    if len(experiments) != 1 and not mixed_designs:
        raise ValueError(f"runs come from different experiments: {experiments}")
    # Exploratory series name each run differently; the design's folder names them all.
    experiment = experiments[0] if len(experiments) == 1 else Path(design).parent.name

    # The copy in each run folder is what that run actually ran under.
    copies = {r: (repo / "runs" / r / "design.md").read_text() for r in run_ids}
    hashes = {r: hashlib.sha256(text.encode()).hexdigest() for r, text in copies.items()}
    groups = {}
    for r in run_ids:
        groups.setdefault(hashes[r], []).append(r)
    mixed = len(groups) > 1
    if mixed and not mixed_designs:
        short = {h[:12]: rs for h, rs in groups.items()}
        raise ValueError(f"the runs' design.md copies differ (one design per record; use --mixed-designs "
                         f"only for runs that were not pre-registered): {short}")
    if mixed and any(hypotheses_section(text) is not None for text in copies.values()):
        raise ValueError("--mixed-designs is only for designs without a #### Hypotheses section: "
                         "a pre-registered record covers exactly one design")

    path = repo / Path(design).parent / "results" / f"{today.isoformat()}_{slug}.md"
    if path.exists():
        raise ValueError(f"{path.relative_to(repo)} already exists")

    hypotheses = hypotheses_section(copies[run_ids[0]])
    if mixed:
        hypotheses_block = "\n".join([
            "No `#### Hypotheses` section in these designs: nothing was pre-registered.",
            "The design was edited between runs; each run's own copy is in its run folder.",
            "",
            "| design.md SHA-256 (first 12) | runs |",
            "|---|---|",
            *[f"| {h[:12]} | {', '.join(rs)} |" for h, rs in groups.items()],
        ])
    elif hypotheses is None:
        hypotheses_block = "No `#### Hypotheses` section in this design: nothing was pre-registered."
    else:
        hypotheses_block = (f"Copied verbatim from `runs/{run_ids[0]}/design.md`, the design every listed run used.\n\n"
                            + hypotheses)

    front_matter = "\n".join([
        "kind: results",
        f"experiment: {experiment}",
        f"design: {design}",
        f"design_sha256: {'mixed' if mixed else hashes[run_ids[0]]}",
        f"preregistered: {'true' if hypotheses is not None else 'false'}",
        f"created: {today.isoformat()}",
        "status: draft",
        "runs:",
        *[f"  - {r}" for r in run_ids],
    ])
    text = (TEMPLATE.read_text()
            .replace("{front_matter}", front_matter)
            .replace("{title}", f"{experiment}: {slug}")
            .replace("{hypotheses}", hypotheses_block))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def add_pm_card(repo: Path, path: Path) -> None:
    """Ask pm for an llm card to fill in the new record."""
    rel = path.relative_to(repo)
    body = (f"Results record stub at {rel} in {repo}. Fill in sections 1 and 3-6 "
            f"(2 is copied from the design), set status: final, run `python -m tools.results index`, "
            f"and commit it with RESULTS.md. The harness won't start a run until the tree is clean.")
    try:
        subprocess.run(["pm", "add", f"Fill in results record {path.stem}", "-t", "llm", "--body", body], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"Could not add the pm card ({error}); add it by hand.", file=sys.stderr)


# ---------- checking and indexing ----------

def check_records(repo: Path) -> list[str]:
    """Problems with the results records (empty = all fine)."""
    problems = []
    index = load_run_index(repo)
    for path, front in find_records(repo):
        rel = path.relative_to(repo)
        absent = [f for f in REQUIRED_FIELDS if f not in front]
        if absent:
            problems.append(f"{rel}: missing front-matter fields {absent}")
            continue
        if front["design_sha256"] == "mixed" and front["preregistered"] is not False:
            problems.append(f"{rel}: a record over mixed designs cannot be pre-registered")
        if front["status"] not in STATUSES:
            problems.append(f"{rel}: status must be one of {STATUSES}, not {front['status']!r}")
        if not isinstance(front["runs"], list) or not front["runs"]:
            problems.append(f"{rel}: runs must be a non-empty list")
            continue
        if path.parent.parent != repo / Path(front["design"]).parent:
            problems.append(f"{rel}: not in the results/ folder next to its design {front['design']}")
        for run_id in front["runs"]:
            entry = index.get(run_id)
            if entry is None:
                problems.append(f"{rel}: run {run_id} is not in runs/index.jsonl")
            elif entry["design"] != front["design"]:
                problems.append(f"{rel}: run {run_id} used {entry['design']}, not {front['design']}")
    return problems


def render_index(repo: Path) -> str:
    """The text of RESULTS.md."""
    lines = [
        "# Results",
        "",
        "<!-- Generated by `python -m tools.results index`. Do not edit by hand. -->",
        "",
        "Every finished experiment design gets one **results record**: a Markdown file in",
        "`experiments/<name>/results/` that says what the design set out to test, over an",
        "explicit list of runs, and what came out. Each run in `runs/` is the raw record;",
        "a results record is the conclusion drawn from a set of them.",
        "",
        "A record has six sections: 1 Intention, 2 Hypothesis (copied verbatim from the",
        "pre-registered design), 3 Results, 4 Deviations, 5 Exploratory / Secondary Analysis,",
        "6 Outlook. Its front matter names the design, the SHA-256 of the design file the",
        "runs used, and every run. Once a record's status is `final`, sections 1-4 are not",
        "rewritten; later commentary goes in sections 5 or 6 as dated additions.",
        "",
        "Make a blank record with `python -m tools.results new <slug> runs/<run> ...`.",
        "See README §2, \"Results records\".",
        "",
    ]
    records = find_records(repo)
    if not records:
        lines.append("No results records yet.")
        return "\n".join(lines) + "\n"
    lines += ["| Record | Experiment | Pre-registered | Status | Runs |",
              "|---|---|---|---|---|"]
    for path, front in records:
        rel = path.relative_to(repo).as_posix()
        runs = front.get("runs") or []
        dates = sorted(r[:10] for r in runs)
        span = f"{len(runs)}" + (f" ({dates[0]} to {dates[-1]})" if dates else "")
        pre = "yes" if front.get("preregistered") is True else "no"
        lines.append(f"| [{path.stem}]({rel}) | {front.get('experiment', '?')} | {pre} | "
                     f"{front.get('status', '?')} | {span} |")
    return "\n".join(lines) + "\n"


def write_index(repo: Path) -> Path:
    path = repo / "RESULTS.md"
    path.write_text(render_index(repo))
    return path


# ---------- command line ----------

def main(argv=None, repo: Path = REPO_ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.results", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="make a blank results record for a finished set of runs")
    new.add_argument("slug", help="short lowercase-hyphenated name, e.g. v2-full-feedback")
    new.add_argument("runs", nargs="+", help="run ids or runs/<id> paths (shell globs work)")
    new.add_argument("--no-pm", action="store_true", help="do not add a pm card")
    new.add_argument("--mixed-designs", action="store_true",
                     help="allow differing design.md copies (only when none has a Hypotheses section)")
    sub.add_parser("index", help="regenerate RESULTS.md")
    sub.add_parser("check", help="report problems with records and with RESULTS.md")
    args = parser.parse_args(argv)

    if args.command == "new":
        try:
            path = make_stub(repo, args.slug, args.runs, datetime.date.today(), args.mixed_designs)
        except ValueError as error:
            print(f"Refused: {error}", file=sys.stderr)
            return 1
        write_index(repo)
        if not args.no_pm:
            add_pm_card(repo, path)
        print(f"Wrote {path.relative_to(repo)} and refreshed RESULTS.md. Neither is committed:")
        print("fill in the record and commit both before the next run (the harness needs a clean tree).")
        return 0

    problems = check_records(repo)
    if args.command == "index":
        if problems:
            print("Not writing RESULTS.md; fix these first:", *problems, sep="\n  ", file=sys.stderr)
            return 1
        write_index(repo)
        print("Wrote RESULTS.md")
        return 0

    # check
    results_md = repo / "RESULTS.md"
    if not results_md.exists() or results_md.read_text() != render_index(repo):
        problems.append("RESULTS.md is out of date: run `python -m tools.results index`")
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
