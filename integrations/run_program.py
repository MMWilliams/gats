"""
Run the company for N months: one long-horizon program planned and executed by
GATS at two levels, on the shared graph.

  python -m integrations.run_program run --months 60 --cases 2 --output C:/Users/reese/gats-program --database C:/Users/reese/gats-program/shared.sqlite
  python -m integrations.run_program run --months 60 --cases 2 --output ... --database ... --resume
  python -m integrations.run_program status --output C:/Users/reese/gats-program

The program is itself a company system. Its tools are whole workstreams:
`run:t02:a` executes this month's supplier-invoice workflow for case a against
a fresh instance of that system with the low-level GATS runtime (MCTS, live
precondition checks, human gates, the shared graph). Its published contract
says the workstream completes; its ground truth is whether the low-level
episode actually reached the goal. A month closes only when every case of
every workstream is done; closing opens the next month.

Level 1, the program: at the start of each month one MCTS plan is created
from live truth over the abstract actions and their dependencies (vendor
onboarding before the PO, the PO before the invoice; invoice, payroll and
bank reconciliation before the month-end close; the close before the
regulatory filing and the board book; NDA and MSA before the enterprise deal;
the deal before customer onboarding, and so on). The plan is saved to
plans/mNNN.json before anything executes, then followed step by step; a
refusal (a dependency that never materialized) triggers a replan from live
truth.

Level 2, the workstreams: the GATS loop of the corporate pass, on the same
shared graph, so every month's drift evidence serves the next month's plans
at both levels.

Checkpoints: every abstract step appends to records.jsonl and rewrites
status.json; `--resume` rebuilds the program state from the records without
re-running finished workstreams. Synthetic systems, simulated approvals.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
import string
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from gats_mcts import TransitionGraph

from .core import AuditedRuntime, CompanySystem, Tool, ToolError, _record_hash, state_hash, verify_chain
from .corporate_tasks import TASKS, instance
from .program_checkpoint import (append_jsonl, atomic_json, cell_summary, check_chain,
                                 check_delta, check_pre_state, read_jsonl, receipt_hash, writer_lock)

APPROVE = lambda tool: True
LAYERS = ("L1", "L1r", "L2")
UNREACHABLE = {"t14", "t30"}  # covered by the corporate pass; a month could never close with them
WORKSTREAMS = [t for t in TASKS if t.id not in UNREACHABLE]
DEPENDENCIES = {
    "t01": ["t41"], "t02": ["t01"], "t04": ["t02", "t03", "t08", "t11"], "t07": ["t33"],
    "t20": ["t25", "t26", "t27"], "t21": ["t04"], "t25": ["t09"], "t27": ["t26"],
    "t31": ["t26", "t47"], "t33": ["t17", "t18"], "t34": ["t33"], "t35": ["t34"],
    "t38": ["t34"], "t41": ["t29"], "t43": ["t33"], "t48": ["t01"], "t50": ["t04", "t21"],
}
MAX_REPAIRS_PER_MONTH = 10


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProgramSystem(CompanySystem):
    """The program as a company: its tools run whole workstreams for the current month."""

    def __init__(self, months, cases, graph, output, workstreams=WORKSTREAMS, budget=48):
        self.workstreams = list(workstreams)
        self.cases = string.ascii_lowercase[:cases]
        ids = {t.id for t in self.workstreams}
        done = {f"done:{t.id}:{c}" for t in self.workstreams for c in self.cases}
        opened = {f"open:{t.id}:{c}" for t in self.workstreams for c in self.cases}
        tools = [Tool(f"run:{t.id}:{c}",
                      frozenset({f"open:{t.id}:{c}"} | {f"done:{d}:{c}" for d in DEPENDENCIES.get(t.id, ()) if d in ids}),
                      frozenset({f"done:{t.id}:{c}"}), frozenset({f"open:{t.id}:{c}"}))
                 for t in self.workstreams for c in self.cases]
        for month in range(1, months + 1):
            opens = {"program:complete"} if month == months else {f"month:{month + 1}"} | opened
            tools.append(Tool(f"close_month_{month:03d}", frozenset({f"month:{month}"} | done),
                              frozenset(opens), frozenset({f"month:{month}"} | done), risk="high"))
        super().__init__("program", {"month:1"} | opened, tools)
        self.months, self.graph, self.output, self.budget = months, graph, Path(output), budget
        self.cells = []
        self.receipts = {}
        self.tasks = {t.id: t for t in self.workstreams}
        self.segment = 0
        for path in sorted((self.output / "cells").glob("m*.jsonl")):
            month = int(path.stem[1:])
            if not 1 <= month <= months:
                raise ValueError("cell receipt outside program configuration")
            for receipt in read_jsonl(path):
                task_id, case = receipt["task"], receipt["case"]
                if task_id not in self.tasks or case not in self.cases or len(case) != 1:
                    raise ValueError("cell receipt differs from program configuration")
                key = (month, task_id, case)
                if key in self.receipts:
                    raise ValueError("duplicate cell audit receipt")
                summary = cell_summary(receipt, month, self.tasks[task_id])
                self.cells.append(summary)
                self.receipts[key] = summary
                self.segment = max(self.segment, receipt.get("segment", 0))

    def month(self):
        return next(int(f.split(":")[1]) for f in self._facts if f.startswith("month:"))

    def call(self, tool_name):
        tool = self.tools[tool_name]
        missing = tool.preconditions - self._facts
        if missing:
            raise ToolError(tool_name, frozenset(missing))
        before = frozenset(self._facts)
        if tool_name.startswith("run:"):
            _, task_id, case = tool_name.split(":")
            self._facts -= tool.effects_del
            if self._run_workstream(self.tasks[task_id], case):
                self._facts |= tool.effects_add
        else:
            self._facts |= tool.effects_add
            self._facts -= tool.effects_del
        after = frozenset(self._facts)
        self.call_log.append(tool_name)
        return after - before, before - after

    def _run_workstream(self, task, case):
        month = self.month()
        key = (month, task.id, case)
        if key in self.receipts:
            return self.receipts[key]["success"]
        label = f"m{month:03d}{case}"
        runtime = AuditedRuntime(instance(task, label), task.goal, budget=self.budget, max_steps=40,
                                 horizon=24, graph=self.graph, agent="program",
                                 task=f"{task.id}/{label}/s{self.segment}")
        started = time.perf_counter()
        success = runtime.run(human_approver=APPROVE)
        usage = runtime.world_model.usage
        summary = {
            "month": month, "task": task.id, "case": case, "success": success, "status": runtime.status,
            "executions": sum(r["type"] == "execution" for r in runtime.records),
            "explorations": runtime.explorations, "divergences": runtime.divergences,
            "drift_events": len(runtime.drift_events),
            "served": {layer: usage.get("served_" + layer, 0) for layer in LAYERS},
            "retrieved_from_graph": runtime.retrieved, "chain_valid": verify_chain(runtime.records),
            "seconds": round(time.perf_counter() - started, 3)}
        folder = self.output / "cells"
        folder.mkdir(exist_ok=True)
        receipt = {"task": task.id, "case": case, "segment": self.segment,
                   "summary": summary, "records": runtime.records}
        receipt["receipt_hash"] = receipt_hash(receipt)
        append_jsonl(folder / f"m{month:03d}.jsonl", receipt)
        self.cells.append(summary)
        self.receipts[key] = summary
        return success

    def restore(self, envelopes):
        """Validate every chain segment and replay abstract effects from checked receipts."""
        self._facts = set(self.initial_facts)
        chains, chain, previous_segment = [], [], None
        used, indexes = set(), {}
        self.executed = {}
        try:
            for envelope in envelopes:
                rec, month = envelope["record"], envelope["month"]
                if rec["seq"] == 0:
                    if chain:
                        check_chain(chain)
                        chains.append(chain)
                    chain = []
                    previous_segment = (month, envelope.get("segment"))
                if (month, envelope.get("segment")) != previous_segment:
                    raise ValueError("invalid audit segment continuity")
                chain.append(rec)
                if ("program:complete" in self.observe() or month != self.month()
                        or envelope["action"] != rec["action"]
                        or envelope["index"] != indexes.get(month, 0)):
                    raise ValueError("invalid audit action/month/index continuity")
                tool = check_pre_state(rec, self)
                if rec["type"] != "execution":
                    continue
                before = self.observe()
                if tool.name.startswith("run:"):
                    _, task, case = tool.name.split(":")
                    key = (month, task, case)
                    if key not in self.receipts or key in used:
                        raise ValueError("abstract audit missing a unique cell receipt")
                    used.add(key)
                    added = tool.effects_add if self.receipts[key]["success"] else frozenset()
                else:
                    added = tool.effects_add
                after = (before - tool.effects_del) | added
                check_delta(rec, before, after)
                self._facts = set(after)
                indexes[month] = indexes.get(month, 0) + 1
                self.executed.setdefault(month, []).append(tool.name)
            if chain:
                check_chain(chain)
                chains.append(chain)
            # A single writer can finish at most one cell ahead of its abstract
            # journal. Anything else is a mismatched or damaged checkpoint.
            orphaned = self.receipts.keys() - used
            self.orphaned = orphaned
            if len(orphaned) > 1:
                raise ValueError("multiple cell receipts lack abstract audit records")
            for month, task, case in orphaned:
                tool = self.tools[f"run:{task}:{case}"]
                if ("program:complete" in self.observe() or month != self.month()
                        or not tool.preconditions <= self.observe()):
                    raise ValueError("orphan cell receipt disagrees with audit state")
            return len(chains)
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid abstract audit checkpoint") from exc


def recover_observed_step(system, graph, envelopes, records_path):
    """Complete a journal append whose abstract observation already committed.

    Reconstruct the original record only if its hash matches the independently
    stored graph source. Reusing that record avoids counting recovery as a new
    observation. If execution stopped before the graph write, the normal path
    will record the transition using the durable cell receipt instead.
    """
    candidates = [(month, f"run:{task}:{case}", system.receipts[(month, task, case)]["success"])
                  for month, task, case in system.orphaned]
    if not candidates and "program:complete" not in system.observe():
        month = system.month()
        name = f"close_month_{month:03d}"
        if system.tools[name].preconditions <= system.observe():
            candidates.append((month, name, True))
    for month, name, success in candidates:
        tool, before = system.tools[name], system.observe()
        added = tool.effects_add if success else frozenset()
        after = (before - tool.effects_del) | added
        previous = [e for e in envelopes if e["month"] == month]
        last = previous[-1] if previous else None
        for observation in graph.observations("program"):
            if (observation["action"] != name or frozenset(observation["before"]) != before
                    or frozenset(observation["after"]) != after
                    or not observation["event"].startswith(f"program/m{month:03d}/s")):
                continue
            _, _, segment_text, seq_text = observation["event"].split("/")
            segment, seq = int(segment_text[1:]), int(seq_text)
            if seq and (last is None or seq != last["record"]["seq"] + 1
                        or last.get("segment", segment) != segment):
                raise ValueError("unrecoverable abstract audit observation")
            prev_hash = last["record"]["record_hash"] if seq else "GENESIS"
            missing = tool.effects_add - before - added
            rec = {"type": "execution", "action": name, "actor": "agent", "basis": "plan",
                   "preconditions": sorted(tool.preconditions), "pre_state": state_hash(before),
                   "post_state": state_hash(after), "added": sorted(after - before),
                   "removed": sorted(before - after),
                   "drift": {"declared_effects_not_delivered": sorted(missing)} if missing else None,
                   "seq": seq, "company": "program", "prev_hash": prev_hash}
            rec["record_hash"] = _record_hash(prev_hash, rec)
            if observation["source"] != "audited-execution:program:" + rec["record_hash"]:
                raise ValueError("unrecoverable abstract audit source hash")
            envelope = {"month": month, "index": len(system.executed.get(month, [])),
                        "action": name, "at": now(), "recovered_from_graph": True, "record": rec}
            if not seq or "segment" in last:
                envelope["segment"] = segment
            # Validate continuity before touching the journal.
            system.restore(envelopes + [envelope])
            append_jsonl(records_path, envelope)
            envelopes.append(envelope)
            return True
    return False


def month_summary(cells, month, seconds, planning_seconds, repairs, chain_valid):
    rows = [c for c in cells if c["month"] == month]
    def total(values):
        values = list(values)
        return None if any(v is None for v in values) else sum(values)

    return {"month": month, "seconds": round(seconds, 1) if seconds is not None else None,
            "planning_seconds": planning_seconds,
            "repairs": repairs, "chain_valid": chain_valid,
            "cells": len(rows), "successes": sum(c["success"] for c in rows),
            "executions": sum(c["executions"] for c in rows),
            "explorations": total(c["explorations"] for c in rows),
            "divergences": total(c["divergences"] for c in rows),
            "drift_events": total(c["drift_events"] for c in rows),
            "served": {layer: total(c["served"][layer] for c in rows) for layer in LAYERS}}


def restore_month_reports(system, report, envelopes):
    month = system.month() if "program:complete" not in system.observe() else system.months + 1
    closed = {m["month"]: m for m in report["month_reports"]}
    if len(closed) != len(report["month_reports"]) or any(m < 1 or m >= month for m in closed):
        raise ValueError("month report disagrees with audit checkpoint")
    for previous in range(1, month):
        rows = [c for c in system.cells if c["month"] == previous]
        if len(rows) != len(system.workstreams) * len(system.cases) or not all(c["success"] for c in rows):
            raise ValueError("closed month lacks successful cell audit receipts")
        if previous in closed:
            if closed[previous]["cells"] != len(rows) or closed[previous]["successes"] != len(rows):
                raise ValueError("month report counts disagree with audit checkpoint")
        else:
            path = system.output / "plans" / f"m{previous:03d}.json"
            plan = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            repairs = sum(e["month"] == previous and e["record"]["type"] != "execution" for e in envelopes)
            closed[previous] = month_summary(system.cells, previous, None, plan.get("planning_seconds"), repairs, True)
            closed[previous].update(graph_observations=None, recovered_from_audit=True)
    report["month_reports"] = [closed[m] for m in sorted(closed)]


def plan_month(runtime, path, progress, *, prefix=(), on_search=None):
    """One modeled plan for the month from live truth, saved before anything executes."""
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if (plan["sequence"][:len(prefix)] != list(prefix)
                or any(name not in runtime.sys.tools for name in plan["sequence"])):
            raise ValueError("saved plan differs from the audit checkpoint or configuration")
        return plan
    started = time.perf_counter()
    sequence = runtime.plan(progress=on_search)
    if sequence is None:
        raise RuntimeError("no modeled plan for the month")
    plan = {"sequence": list(prefix) + sequence, "planning_seconds": round(time.perf_counter() - started, 1),
            "searches": len(runtime.search_results),
            "simulations": sum(r.simulations for r in runtime.search_results),
            "model_requests": sum(r.model_requests for r in runtime.search_results), "created_at": now()}
    atomic_json(path, plan)
    if progress:
        progress(f"plan {path.stem}: {len(sequence)} steps in {plan['planning_seconds']}s")
    return plan


def run_program(months, cases, output, database, *, resume=False, limit=None, budget=48,
                workstreams=WORKSTREAMS, progress=None):
    if type(months) is not int or months < 1:
        raise ValueError("months must be a positive integer")
    if type(cases) is not int or not 1 <= cases <= len(string.ascii_lowercase):
        raise ValueError("cases must be an integer from 1 to 26")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output):
        return _run_program(months, cases, output, database, resume=resume, limit=limit,
                            budget=budget, workstreams=list(workstreams), progress=progress)


def _run_program(months, cases, output, database, *, resume, limit, budget, workstreams, progress):
    records_path, status_path, report_path = output / "records.jsonl", output / "status.json", output / "report.json"
    config_path = output / "configuration.json"
    if not resume and any((output / name).exists() for name in
                          ("records.jsonl", "status.json", "report.json", "configuration.json", "plans", "cells")):
        raise ValueError("output already holds a program run; pass --resume or choose a new directory")
    configuration = {"months": months, "cases": cases, "budget": budget,
                     "workstreams": [t.id for t in workstreams],
                     "dependencies": {k: v for k, v in DEPENDENCIES.items() if k in {t.id for t in workstreams}}}
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != configuration:
        raise ValueError("program configuration differs from checkpoint")
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {
        "started_at": now(), "months": months, "cases": cases, "status": "running"}
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {
        "schema": "gats-program-v2", "months": months, "cases": cases,
        "workstreams": configuration["workstreams"], "dependencies": configuration["dependencies"],
        "month_reports": [], "status": "running"}
    for snapshot in (status, report):
        if any(snapshot.get(k, v) != v for k, v in configuration.items()):
            raise ValueError("program configuration differs from checkpoint")
    if not config_path.exists() and status_path.exists() and budget != 48:
        raise ValueError("legacy program configuration used budget 48")
    envelopes = read_jsonl(records_path)
    # Validate files before opening a writable graph or reserving a new segment.
    system = ProgramSystem(months, cases, None, output, workstreams, budget)
    system.restore(envelopes)
    size = len(system.workstreams) * cases + 8
    done_this_call = 0
    restore_month_reports(system, report, envelopes)
    report["status"] = "running"
    with closing(TransitionGraph(database, store_predictions=False)) as graph:
        system.graph = graph
        if graph.validate():
            raise ValueError("shared graph failed integrity validation")
        # Catalog compatibility must also hold when --limit=0 only validates a checkpoint.
        AuditedRuntime(system, {"program:complete"}, graph=graph)
        if recover_observed_step(system, graph, envelopes, records_path):
            restore_month_reports(system, report, envelopes)
        month = system.month() if "program:complete" not in system.observe() else months + 1
        month_index = len(system.executed.get(month, []))
        executed_total = sum(e["record"]["type"] == "execution" for e in envelopes)
        chain_count = sum(e["record"]["seq"] == 0 for e in envelopes)
        known_segment = max(status.get("segments", 0), system.segment,
                            max((e.get("segment", 0) for e in envelopes), default=0))
        segment = (known_segment or chain_count) + 1
        system.segment = segment
        atomic_json(config_path, configuration)
        status.update(status="running", segments=segment, pid=os.getpid(), month=month,
                      index=month_index, executed_total=executed_total, cells=len(system.cells), updated_at=now())
        atomic_json(status_path, status)  # reserve segment before any execution evidence
        report.update(cells=system.cells, updated_at=now())
        atomic_json(report_path, report)
        while month <= months and (limit is None or done_this_call < limit):
            goal = {"program:complete"} if month == months else {f"month:{month + 1}"}
            runtime = AuditedRuntime(system, goal, budget=budget, max_steps=size, horizon=size,
                                     graph=graph, agent="program", task=f"m{month:03d}/s{segment}")
            planning_started = time.perf_counter()
            status.update(month=month, index=month_index, phase="planning", planning_searches=0,
                          planning_model_requests=0, planning_elapsed_seconds=0, updated_at=now())
            atomic_json(status_path, status)

            def on_search(searches, result):
                status.update(planning_searches=searches,
                              planning_model_requests=sum(r.model_requests for r in runtime.search_results),
                              planning_elapsed_seconds=round(time.perf_counter() - planning_started, 1),
                              updated_at=now())
                atomic_json(status_path, status)

            plan_path = output / "plans" / f"m{month:03d}.json"
            plan = plan_month(runtime, plan_path, progress, prefix=system.executed.get(month, []), on_search=on_search)
            steps = list(plan["sequence"])
            repairs = sum(e["month"] == month and e["record"]["type"] != "execution" for e in envelopes)
            index, month_started = month_index, time.perf_counter()
            while index < len(steps) and (limit is None or done_this_call < limit):
                name = steps[index]
                ok = runtime.step(name, APPROVE, "plan")
                record = runtime.records[-1]
                append_jsonl(records_path, {"month": month, "segment": segment, "index": index,
                                            "action": name, "at": now(), "record": record})
                if ok:
                    index += 1
                    executed_total += 1
                    done_this_call += 1
                else:
                    # A dependency never materialized: replan the rest of the month from live truth.
                    repairs += 1
                    planning_started = time.perf_counter()
                    status.update(phase="planning", updated_at=now())
                    atomic_json(status_path, status)
                    repaired = runtime.plan(progress=on_search) if repairs <= MAX_REPAIRS_PER_MONTH else None
                    if not repaired:
                        status.update(status="stalled", stalled_at=now(), action=name)
                        report["status"] = "stalled"
                        break
                    steps = steps[:index] + repaired
                    plan.update(sequence=steps, repairs=repairs, repaired_at=now())
                    atomic_json(plan_path, plan)
                status.update(phase="executing", index=index, steps_in_month=len(steps), updated_at=now(),
                              executed_total=executed_total, chain_head=runtime.chain_head(),
                              cells=len(system.cells))
                atomic_json(status_path, status)
                if progress and record["type"] == "execution":
                    progress(f"m{month:03d} {index:>3}/{len(steps)} {name:<18} "
                             f"{'ok' if ok else 'REFUSED'} cells={len(system.cells)}")
            if status["status"] == "stalled" or index < len(steps):
                break  # stalled, or the step limit was reached mid-month; resume continues here
            if not goal <= system.observe():
                status.update(status="stalled", stalled_at=now(), reason="plan exhausted before month close")
                report["status"] = "stalled"
                break
            summary = month_summary(system.cells, month, None if month_index else time.perf_counter() - month_started,
                                    plan["planning_seconds"], repairs, verify_chain(runtime.records))
            summary["graph_observations"] = graph.db.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            report["month_reports"].append(summary)
            report.update(cells=system.cells, updated_at=now())
            atomic_json(report_path, report)
            if progress:
                progress(f"month {month} closed in {summary['seconds']}s (plan {summary['planning_seconds']}s): "
                         f"{summary['successes']}/{summary['cells']} cells, explore={summary['explorations']} "
                         f"diverge={summary['divergences']} repairs={repairs}")
            month += 1
            month_index = 0
        if "program:complete" in system.observe():
            status.update(status="complete", phase="complete", finished_at=status.get("finished_at", now()))
            report["status"] = "complete"
        status.update(updated_at=now(), executed_total=executed_total, cells=len(system.cells))
        atomic_json(status_path, status)
        report.update(status=report["status"], integrity_errors=graph.validate(), cells=system.cells,
                      updated_at=now())
        atomic_json(report_path, report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--months", type=int, required=True)
    run.add_argument("--cases", type=int, default=1, help="case instances of every workstream per month")
    run.add_argument("--output", required=True)
    run.add_argument("--database", required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--limit", type=int, help="abstract steps to execute in this invocation")
    run.add_argument("--budget", type=int, default=48)
    status = commands.add_parser("status")
    status.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "status":
        print(Path(args.output, "status.json").read_text(encoding="utf-8"))
        return 0
    report = run_program(args.months, args.cases, args.output, args.database, resume=args.resume,
                         limit=args.limit, budget=args.budget, progress=print)
    print(json.dumps({"status": report["status"], "months_closed": len(report["month_reports"]),
                      "cells": len(report["cells"]), "integrity_errors": report["integrity_errors"]}, indent=2))
    return 0 if report["status"] in {"complete", "running"} else 1


if __name__ == "__main__":
    sys.exit(main())
