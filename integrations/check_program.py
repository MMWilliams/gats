"""Inspect program progress or require completion, using a read-only snapshot.

python -m integrations.check_program --output PATH --months 95 --cases 2 --require-complete

Exit codes: 0 = requested check passed, 1 = invalid evidence, 2 = valid but
incomplete when --require-complete was requested. Program evidence and snapshots
are unchanged. SQLite may create its standard WAL/shared-memory sidecars.
"""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from gats_mcts import TransitionGraph
from .core import AuditedRuntime, state_hash
from .corporate_tasks import instance
from .program_checkpoint import atomic_json, read_jsonl
from .run_program import DEPENDENCIES, LAYERS, ProgramSystem, WORKSTREAMS


def _files(output):
    paths = [output / name for name in ("configuration.json", "status.json", "report.json")]
    paths += sorted((output / "cells").glob("m*.jsonl"))
    paths += sorted((output / "plans").glob("m*.json"))
    if (output / "records.jsonl").exists():
        paths.append(output / "records.jsonl")
    return {p.relative_to(output).as_posix(): p.read_bytes() for p in paths}


@contextmanager
def _snapshot(output, database):
    # File bytes must remain unchanged across the SQLite backup. Observations
    # precede their journal appends, so every copied record must be in this DB.
    # Extra observations from an in-flight or interrupted execution are allowed.
    with tempfile.TemporaryDirectory(prefix="gats-inspect-") as folder, closing(TransitionGraph()) as graph:
        copied = Path(folder)
        for _ in range(3):
            before = _files(output)
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as source:
                source.backup(graph.db)
            if before == _files(output):
                break
        else:
            raise ValueError("checkpoint changed during inspection; retry when a snapshot is stable")
        for name, content in before.items():
            path = copied / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        hashes = {name: hashlib.sha256(content).hexdigest() for name, content in before.items()}
        yield copied, graph, hashes


def check_program(output, database=None, *, months, cases, budget=48, workstreams=WORKSTREAMS):
    """Return evidence, errors and pending criteria; never resume or execute a plan."""
    if type(months) is not int or months < 1 or type(cases) is not int or not 1 <= cases <= 26:
        raise ValueError("months must be positive and cases must be in 1..26")
    output = Path(output)
    database = Path(database) if database is not None else output / "shared.sqlite"
    workstreams = list(workstreams)
    ids = [task.id for task in workstreams]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("workstreams must be nonempty and unique")
    expected = {"months": months, "cases": cases, "budget": budget, "workstreams": ids,
                "dependencies": {k: v for k, v in DEPENDENCIES.items() if k in ids}}
    with _snapshot(output, database) as (copied, graph, hashes):
        load = lambda name: json.loads((copied / name).read_text(encoding="utf-8"))
        config, status, report = (load(name) for name in ("configuration.json", "status.json", "report.json"))
        if config != expected:
            raise ValueError("program configuration differs from requested acceptance criteria")
        for snapshot in (status, report):
            if any(snapshot.get(k, v) != v for k, v in expected.items()):
                raise ValueError("snapshot configuration differs from requested acceptance criteria")
        system = ProgramSystem(months, cases, None, copied, workstreams, budget)
        envelopes = read_jsonl(copied / "records.jsonl")
        chains = system.restore(envelopes)  # Includes isolated replay of hashed cell receipts.
        errors = graph.validate()
        # Graph structural integrity does not establish compatibility with the
        # published tool API or the runtime's model policy. Build expected
        # catalogs in a separate empty graph, never by trusting stored effects.
        used_namespaces = {"program"} | {cell["task"] for cell in system.cells}
        with closing(TransitionGraph()) as reference:
            for fresh in [system] + [instance(task, "catalog-check") for task in workstreams]:
                namespace = fresh.company_id
                stored = graph.catalog(namespace)
                if stored is None:
                    if namespace in used_namespaces:
                        errors.append(f"missing required graph catalog: {namespace}")
                    continue
                AuditedRuntime(fresh, set(), graph=reference)
                if stored != reference.catalog(namespace):
                    errors.append(f"graph catalog differs from runtime contracts or policy: {namespace}")
        pending, unverifiable = [], []
        cells = system.cells
        executions = [e for e in envelopes if e["record"]["type"] == "execution"]
        closed = [e["month"] for e in executions if e["action"].startswith("close_month_")]
        cells_per_month = len(ids) * cases
        expected_cells = months * cells_per_month
        expected_executions = expected_cells + months
        goal_reached = "program:complete" in system.observe()
        if closed != list(range(1, len(closed) + 1)):
            errors.append("closed months are not consecutive")
        if not all(c["success"] and c["chain_valid"] for c in cells):
            errors.append("unsuccessful or invalid cell receipt")
        reported_cells = report.get("cells", [])
        if reported_cells != cells[:len(reported_cells)]:
            errors.append("reported cells disagree with replayed receipts")

        # These comparisons are independent of the saved aggregate report.
        month_reports = report.get("month_reports", [])
        if [m["month"] for m in month_reports] != closed[:len(month_reports)]:
            errors.append("month reports disagree with closed-month audit")
        for summary in month_reports:
            month = summary["month"]
            rows = [c for c in cells if c["month"] == month]
            totals = {"cells": len(rows), "successes": sum(c["success"] for c in rows),
                      "repairs": sum(e["month"] == month and e["record"]["type"] != "execution" for e in envelopes),
                      "chain_valid": True}
            for key in ("executions", "explorations", "divergences", "drift_events"):
                values = [c[key] for c in rows]
                if all(value is not None for value in values):
                    totals[key] = sum(values)
                else:
                    unverifiable.append(f"month {month}: {key}")
            if len(rows) != cells_per_month or any(summary.get(k) != v for k, v in totals.items()):
                errors.append(f"month {month} totals disagree with replayed receipts")
            for layer in LAYERS:
                values = [c["served"][layer] for c in rows]
                if all(value is not None for value in values):
                    if summary.get("served", {}).get(layer) != sum(values):
                        errors.append(f"month {month} {layer} usage disagrees with receipts")
                else:
                    unverifiable.append(f"month {month}: served {layer}")
            plan_path = copied / "plans" / f"m{month:03d}.json"
            if not plan_path.exists():
                errors.append(f"month {month} has no saved plan")
            else:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                if plan["sequence"] != system.executed.get(month, []):
                    errors.append(f"month {month} saved plan differs from executed actions")
                if summary.get("planning_seconds") != plan.get("planning_seconds"):
                    errors.append(f"month {month} planning time differs from saved plan")

        # Integrity of an internally consistent graph alone does not prove that
        # these audit records are actually present. Match their exact provenance
        # and transitions. Repeated interrupted attempts may share a source hash.
        observations = {}
        for namespace in graph.namespaces():
            for observation in graph.observations(namespace):
                key = (namespace, observation["source"])
                transition = (observation["action"], state_hash(observation["before"]),
                              state_hash(observation["after"]))
                observations.setdefault(key, set()).add(transition)
        records = [e["record"] for e in envelopes]
        for path in sorted((copied / "cells").glob("m*.jsonl")):
            for receipt in read_jsonl(path):
                records.extend(receipt["records"])
        linked = 0
        for record in records:
            if record["type"] != "execution":
                continue
            key = (record["company"], "audited-execution:program:" + record["record_hash"])
            transition = (record["action"], record["pre_state"], record["post_state"])
            if transition not in observations.get(key, ()):
                errors.append(f"execution missing matching graph evidence: {record['company']}/{record['record_hash']}")
            else:
                linked += 1

        if goal_reached:
            if len(cells) != expected_cells or len(executions) != expected_executions or len(closed) != months:
                errors.append("terminal program state has incorrect cell/month/execution counts")
        else:
            pending.append("program goal has not been reached")
            if status.get("status") == "complete" or report.get("status") == "complete":
                errors.append("completion label contradicts the replayed program state")
        if status.get("status") != "complete" or report.get("status") != "complete":
            pending.append("writer has not finalized status and report")
        if len(reported_cells) != expected_cells or len(month_reports) != months:
            pending.append("whole-run report does not yet contain every required cell and month")
        if report.get("status") == "complete":
            if reported_cells != cells or len(month_reports) != months:
                errors.append("completed report is missing required cells or months")
            if report.get("integrity_errors") != []:
                errors.append("completed report lacks a clean graph integrity result")
        if status.get("status") == "complete":
            if status.get("cells") != len(cells) or status.get("executed_total") != len(executions):
                errors.append("completed status counts disagree with replayed evidence")
        counts = {table: graph.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in ("catalogs", "states", "observations", "predictions")}
        return {
            "schema": "gats-program-check-v1", "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "output": str(output.resolve()), "database": str(database.resolve()),
            "expected": {"months": months, "cases": cases, "workstreams": len(ids), "cells": expected_cells,
                         "abstract_executions": expected_executions},
            "complete": not errors and not pending, "checkpoint_valid": not errors,
            "reported_status": status.get("status"), "phase": status.get("phase"), "writer_pid": status.get("pid"),
            "months_closed": len(closed), "cells": len(cells), "successes": sum(c["success"] for c in cells),
            "abstract_executions": len(executions), "audit_segments": chains, "graph_linked_executions": linked,
            "graph": counts, "graph_sha256": graph.export()["sha256"], "errors": errors, "pending": pending,
            "legacy_metrics_not_independently_verifiable": unverifiable,
            "month_reports": month_reports, "checkpoint_sha256": hashes,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--database")
    parser.add_argument("--months", type=int, required=True)
    parser.add_argument("--cases", type=int, required=True)
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--json", type=Path, help="save inspection evidence outside the live output directory")
    args = parser.parse_args(argv)
    if args.json and args.json.resolve().is_relative_to(Path(args.output).resolve()):
        parser.error("--json must be outside the live program directory")
    database = Path(args.database) if args.database else Path(args.output) / "shared.sqlite"
    protected = {Path(str(database.resolve()) + suffix) for suffix in ("", "-wal", "-shm", "-journal")}
    if args.json and args.json.resolve() in protected:
        parser.error("--json cannot overwrite the source database or SQLite sidecars")
    try:
        result = check_program(args.output, args.database, months=args.months, cases=args.cases, budget=args.budget)
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        result = {"complete": False, "checkpoint_valid": False, "errors": [str(exc)]}
    if args.json:
        atomic_json(args.json, result)
    print(json.dumps(result, indent=2))
    if not result["checkpoint_valid"]:
        return 1
    return 2 if args.require_complete and not result["complete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
