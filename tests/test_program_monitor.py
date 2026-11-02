"""The observer must never confuse a label, process or partial write with proof."""
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from integrations import monitor_program as monitor
from integrations.check_program import check_program
from integrations.corporate_tasks import BY_ID
from integrations.run_program import run_program

SMALL = [BY_ID[t] for t in ("t29", "t41", "t01")]


class Probe:
    identity = "original-process"
    created_at = None

    def __init__(self, alive=True):
        self.is_alive, self.closed = alive, False

    def alive(self):
        return self.is_alive

    def close(self):
        self.closed = True


def fixture(tmp_path, *, real=False, limit=None):
    output, database, destination = tmp_path / "run", tmp_path / "shared.sqlite", tmp_path / "monitor"
    if real:
        run_program(1, 1, output, database, workstreams=SMALL, limit=limit)
    else:
        output.mkdir()
        (output / "status.json").write_text(json.dumps({"started_at": "2026-11-02T00:00:00+00:00",
                                                        "pid": os.getpid(), "segments": 1, "status": "running"}))
        (output / "report.json").write_text('{"status":"running","month_reports":[]}')
    return output, database, destination


def result(*, complete=False, cells=0):
    return {"checkpoint_valid": True, "complete": complete, "checked_at": "2026-11-02T00:00:00+00:00",
            "cells": cells, "months_closed": int(complete), "errors": [],
            "pending": [] if complete else ["not complete"]}


def run(paths, **kwargs):
    output, database, destination = paths
    return monitor.monitor_program(output, destination, database=database, months=1, cases=1,
                                   interval=0.01, **kwargs)


def no_sleep(_):
    pytest.fail("monitor unexpectedly waited")


@pytest.mark.parametrize("partial_run", [False, True])
def test_real_program_inspection_keeps_existing_evidence_unchanged(tmp_path, partial_run):
    paths = fixture(tmp_path, real=True, limit=1 if partial_run else None)
    output, database, destination = paths
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    probe = Probe(alive=False)
    state = run(paths, _inspect=partial(check_program, workstreams=SMALL), _probe=lambda _: probe, _sleep=no_sleep)
    assert state["status"] == ("interrupted" if partial_run else "complete")
    assert state["completion_current"] is not partial_run
    assert state["cells"] == (1 if partial_run else 3)
    assert (destination / "completion.json").exists() is not partial_run
    assert probe.closed
    assert all(p.read_bytes() == content for p, content in before.items())
    assert json.loads((destination / "progress.json").read_text())["checkpoint_valid"]


def test_only_report_changes_trigger_routine_inspection(tmp_path):
    paths = fixture(tmp_path)
    probe, calls, sleeps = Probe(), [], []

    def inspect(*args, **kwargs):
        calls.append(1)
        return result(complete=len(calls) == 2, cells=3 if len(calls) == 2 else 0)

    def sleep(_):
        sleeps.append(1)
        status_path = paths[0] / "status.json"
        status = json.loads(status_path.read_text())
        status["planning_searches"] = len(sleeps)
        status_path.write_text(json.dumps(status))
        if len(sleeps) == 2:
            (paths[0] / "report.json").write_text('{"status":"complete"}')
        assert len(sleeps) <= 2

    state = run(paths, _inspect=inspect, _probe=lambda _: probe, _sleep=sleep)
    assert state["status"] == "complete" and len(calls) == len(sleeps) == 2


def test_complete_label_waits_for_final_report_while_writer_alive(tmp_path):
    paths = fixture(tmp_path)
    status_path = paths[0] / "status.json"
    status = json.loads(status_path.read_text())
    status["status"] = "complete"
    status_path.write_text(json.dumps(status))
    answers = iter([result(), result(complete=True, cells=3)])
    calls = []

    def sleep(_):
        assert not (paths[2] / "completion.json").exists()
        calls.append(1)

    state = run(paths, _inspect=lambda *a, **k: next(answers), _probe=lambda _: Probe(), _sleep=sleep)
    assert state["status"] == "complete" and len(calls) == 1


@pytest.mark.parametrize("complete_at_exit", [False, True])
def test_writer_exit_forces_one_final_inspection(tmp_path, complete_at_exit):
    paths = fixture(tmp_path)
    probe, calls = Probe(), []

    def inspect(*args, **kwargs):
        calls.append(1)
        return result(complete=complete_at_exit and len(calls) == 2)

    state = run(paths, _inspect=inspect, _probe=lambda _: probe,
                _sleep=lambda _: setattr(probe, "is_alive", False))
    assert len(calls) == 2
    assert state["status"] == ("complete" if complete_at_exit else "interrupted")


@pytest.mark.parametrize("change", ["pid", "segment", "reuse"])
def test_different_process_cannot_keep_monitor_alive(tmp_path, change):
    paths = fixture(tmp_path)
    probe, calls = Probe(), []

    def sleep(_):
        status_path = paths[0] / "status.json"
        status = json.loads(status_path.read_text())
        if change == "pid":
            status["pid"] += 1
        elif change == "segment":
            status["segments"] += 1
        else:
            status["updated_at"] = "2026-11-02T00:00:00+00:00"
            probe.created_at = 1793577602.0  # Later than the original heartbeat.
        status_path.write_text(json.dumps(status))

    def inspect(*args, **kwargs):
        calls.append(1)
        return result()

    state = run(paths, _inspect=inspect, _probe=lambda _: probe, _sleep=sleep)
    assert state["status"] == "interrupted" and len(calls) == 2
    assert state["reason"] == ("writer PID reused" if change == "reuse" else "writer changed")


@pytest.mark.parametrize("recover", [False, True])
def test_failed_inspections_retry_boundedly_and_preserve_errors(tmp_path, recover):
    paths = fixture(tmp_path)
    calls = []

    def inspect(*args, **kwargs):
        calls.append(1)
        if recover and len(calls) == 2:
            return result(complete=True)
        raise ValueError("checkpoint changed during inspection")

    state = run(paths, _inspect=inspect, _probe=lambda _: Probe(), _sleep=lambda _: None)
    assert state["status"] == ("complete" if recover else "failed")
    assert len(calls) == (2 if recover else 3)
    events = [json.loads(line) for line in (paths[2] / "events.jsonl").read_text().splitlines()]
    assert any(e["errors"] == ["checkpoint changed during inspection"] for e in events)
    assert (paths[2] / "completion.json").exists() is recover


@pytest.mark.parametrize("pid", [True, 0, -1, "123", None, "missing"])
def test_invalid_writer_pid_cannot_become_a_process_probe(tmp_path, pid):
    paths = fixture(tmp_path)
    path = paths[0] / "status.json"
    value = json.loads(path.read_text())
    if pid == "missing":
        value.pop("pid")
    else:
        value["pid"] = pid
    path.write_text(json.dumps(value))
    state = run(paths, _probe=lambda _: pytest.fail("invalid PID reached probe"), _sleep=lambda _: None)
    assert state["status"] == "failed" and state["consecutive_errors"] == 3


def test_probe_creation_failure_retries_without_retaining_half_initialized_identity(tmp_path):
    paths = fixture(tmp_path)
    calls = []

    def probe(_):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("temporary process access failure")
        return Probe()

    state = run(paths, _inspect=lambda *a, **k: result(complete=True), _probe=probe, _sleep=lambda _: None)
    assert state["status"] == "complete" and len(calls) == 2


@pytest.mark.parametrize("location", ["inside", "ancestor", "database", "sidecar"])
def test_destination_cannot_overlap_program_or_source_database(tmp_path, location):
    output, database, destination = fixture(tmp_path)
    if location == "inside":
        destination = output / "monitor"
    elif location == "ancestor":
        destination = tmp_path
    else:
        database = destination / ("progress.json" if location == "database" else "state.json-wal")
    with pytest.raises(ValueError, match="destination"):
        monitor.monitor_program(output, destination, database=database, months=1, cases=1)


def test_destination_is_bound_to_same_run(tmp_path):
    paths = fixture(tmp_path)
    run(paths, _inspect=lambda *a, **k: result(complete=True), _probe=lambda _: Probe(), _sleep=no_sleep)
    before = (paths[2] / "completion.json").read_bytes()
    path = paths[0] / "status.json"
    value = json.loads(path.read_text())
    value["started_at"] = "another run"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="different program configuration"):
        run(paths, _sleep=no_sleep)
    assert (paths[2] / "completion.json").read_bytes() == before


@contextmanager
def child(code, *args):
    process = subprocess.Popen([sys.executable, "-u", "-c", code, *map(str, args)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "ready"
        yield process
    finally:
        if process.poll() is None:
            process.communicate("exit\n", timeout=10)


def test_real_process_probe_retains_original_process_identity():
    with child("import sys; print('ready'); sys.stdin.readline()") as process:
        probe = monitor.ProcessProbe(process.pid)
        try:
            identity = probe.identity
            assert identity is not None and probe.alive()
            process.communicate("exit\n", timeout=10)
            assert not probe.alive() and probe.identity == identity
        finally:
            probe.close()


def test_second_process_monitor_cannot_take_same_lock(tmp_path):
    paths = fixture(tmp_path)
    paths[2].mkdir()
    code = "from pathlib import Path; import sys; from integrations.program_checkpoint import writer_lock; " \
           "\nwith writer_lock(Path(sys.argv[1])):\n print('ready'); sys.stdin.readline()"
    with child(code, paths[2]):
        with pytest.raises(ValueError, match="active writer"):
            run(paths, _sleep=no_sleep)
        assert not (paths[2] / "state.json").exists()
