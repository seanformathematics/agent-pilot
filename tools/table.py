"""Tables of finished runs, for looking at the data in a notebook.

    from tools.table import runs, agents, submissions

    runs()                                   one row per run (runs/index.jsonl)
    agents(record)                           one row per configured agent, with its end status
    submissions(record)                      one row per accepted submission
    submissions(record, explode="points")    one row per item of the submission's "points" list

Each function takes the runs to read as its first argument:

    nothing                      every run in runs/index.jsonl
    a results record (.md)       the runs listed in its front matter
    a run id or run folder       that run
    a list of ids or folders     those runs

The tables hold what the agents submitted and what the harness recorded, and
nothing else: no reference values, no grading. Anything that needs the
experiment's analysis (a pull, a pass/fail) is added by the experiment's own
code on top of these tables.

This module knows nothing about any experiment. It only reads: it never
writes into runs/ or measurements/. It does not verify the logs' hash chains
(``python -m harness.verify`` does), so it is for exploring; a number that
goes into a results record should come from a committed script. It is not
part of the harness, which never imports it.
"""

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent

# Columns that identify a row's run, copied from the run folder's config.yaml.
RUN_COLUMNS = ["experiment", "topology", "model", "effort"]


def read_index(repo: Path = ROOT) -> dict[str, dict]:
    """runs/index.jsonl as {run id: index line}."""
    lines = (repo / "runs" / "index.jsonl").read_text().splitlines()
    return {entry["run_id"]: entry for entry in map(json.loads, lines)}


def run_ids(source=None, repo: Path = ROOT) -> list[str]:
    """The run ids that `source` names (see the module documentation)."""
    if source is None:
        return list(read_index(repo))
    if isinstance(source, (str, Path)) and str(source).endswith(".md"):
        front = Path(source).read_text().split("---")[1]
        return list(yaml.safe_load(front)["runs"])
    if isinstance(source, (str, Path)):
        source = [source]
    return [Path(item).name for item in source]


def run_info(run_dir: Path) -> dict:
    """The columns every table starts with, from the run folder's own config."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    info = {"run_id": run_dir.name}
    for column in RUN_COLUMNS:
        info[column] = config.get(column)
    return info


def agent_logs(run_dir: Path) -> list[Path]:
    """Every log in a run folder: one per agent subfolder, or the run's own."""
    return sorted(run_dir.glob("*/log.jsonl")) or [run_dir / "log.jsonl"]


def accepted(run_dir: Path) -> list[dict]:
    """The data of every submission_accepted entry in a run, with its place in the log."""
    found = []
    for log in agent_logs(run_dir):
        if not log.exists():
            continue
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            if entry["kind"] == "submission_accepted":
                found.append({"agent": entry["data"]["agent_id"], "attempt": entry["data"]["attempt"],
                              "seq": entry["seq"], "submission": entry["data"]["submission"]})
    return found


def runs(source=None, repo: Path = ROOT) -> pd.DataFrame:
    """One row per run: the simple fields of its line in runs/index.jsonl."""
    index = read_index(repo)
    rows = []
    for run_id in run_ids(source, repo):
        entry = index[run_id]
        row = {key: value for key, value in entry.items() if not isinstance(value, (dict, list))}
        analysis = entry.get("analysis") or {}
        row["estimate"], row["passed"] = analysis.get("estimate"), analysis.get("passed")
        rows.append(row)
    return pd.DataFrame(rows)


def agents(source=None, repo: Path = ROOT) -> pd.DataFrame:
    """One row per configured agent: its end status and how many submissions were accepted.

    The status is the harness's own, from runs/index.jsonl. An agent the
    config names but the index has no status for gets "no_status": the run
    stopped before the agent's turn, or while it was working (a host
    failure). Its folder in the run, if there is one, says which.
    """
    index = read_index(repo)
    rows = []
    for run_id in run_ids(source, repo):
        run_dir = repo / "runs" / run_id
        config = yaml.safe_load((run_dir / "config.yaml").read_text())
        statuses = index[run_id].get("agent_statuses", {})
        counts = {}
        for item in accepted(run_dir):
            counts[item["agent"]] = counts.get(item["agent"], 0) + 1
        for agent in config["agents"]:
            rows.append({**run_info(run_dir), "agent": agent["id"], "role": agent.get("role"),
                         "status": statuses.get(agent["id"], "no_status"),
                         "accepted": counts.get(agent["id"], 0)})
    return pd.DataFrame(rows)


def submissions(source=None, explode: str | None = None, repo: Path = ROOT) -> pd.DataFrame:
    """One row per accepted submission, its fields as columns.

    With `explode` naming a field that holds a list of objects (the Ising
    submission's "points"), there is one row per object instead: the object's
    fields become columns, next to the submission's other fields, and `item`
    is the object's position in the list. An agent with several accepted
    submissions has rows for each; `attempt` and `seq` tell them apart.
    """
    rows = []
    for run_id in run_ids(source, repo):
        run_dir = repo / "runs" / run_id
        info = run_info(run_dir)
        for item in accepted(run_dir):
            head = {**info, "agent": item["agent"], "attempt": item["attempt"], "seq": item["seq"]}
            fields = dict(item["submission"])
            if explode is None:
                rows.append(checked_merge(head, fields))
                continue
            objects = fields.pop(explode)
            head = checked_merge(head, fields)
            for position, obj in enumerate(objects):
                rows.append(checked_merge({**head, "item": position}, obj))
    return pd.DataFrame(rows)


def checked_merge(left: dict, right: dict) -> dict:
    """The two dicts as one row; a column name in both is an error, never a silent overwrite."""
    clash = sorted(set(left) & set(right))
    if clash:
        raise ValueError(f"column names used twice: {clash}")
    return {**left, **right}
