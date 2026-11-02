"""Watch a program without controlling its writer; save acceptance when complete.

All monitor files live in --destination, separate from the program and database.
Exit 0 means verified complete, 1 means invalid evidence/monitor failure, and
2 means the writer exited, changed, or stalled before verified completion.
On restart, an older completion.json is retained as historical evidence; only
state.json status=complete with completion_current=true certifies this monitor's
latest inspection. Inspecting an artifact's existence alone is insufficient.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time

from .check_program import check_program
from .program_checkpoint import append_jsonl, atomic_json, writer_lock


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProcessProbe:
    """Retain process identity: a reused PID must never revive an exited writer."""

    def __init__(self, pid):
        if type(pid) is not int or pid <= 0:
            raise ValueError("writer PID must be a positive integer")
        self.pid, self.handle, self.identity, self.created_at = pid, None, None, None
        if os.name == "nt":
            from ctypes import wintypes
            self.api = ctypes.WinDLL("kernel32", use_last_error=True)
            self.api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self.api.OpenProcess.restype = wintypes.HANDLE
            self.api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            self.api.WaitForSingleObject.restype = wintypes.DWORD
            self.api.CloseHandle.argtypes = [wintypes.HANDLE]
            self.api.CloseHandle.restype = wintypes.BOOL
            self.api.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            self.api.GetProcessTimes.restype = wintypes.BOOL
            self.handle = self.api.OpenProcess(0x00100000 | 0x1000, False, pid)
            if not self.handle:
                error = ctypes.get_last_error()
                if error not in (87, 1168):  # A process that already exited is not an access failure.
                    raise ctypes.WinError(error)
                return
            stamps = [wintypes.FILETIME() for _ in range(4)]
            if not self.api.GetProcessTimes(self.handle, *(ctypes.byref(stamp) for stamp in stamps)):
                error = ctypes.get_last_error()
                self.close()
                raise ctypes.WinError(error)
            self.identity = (stamps[0].dwHighDateTime << 32) | stamps[0].dwLowDateTime
            self.created_at = self.identity / 10_000_000 - 11_644_473_600
        elif Path("/proc").is_dir():
            record = self._proc_record()
            self.identity = record[19] if record else None
        else:
            raise OSError("process identity monitoring requires Windows or Linux /proc")

    def _proc_record(self):
        try:
            return Path(f"/proc/{self.pid}/stat").read_text().rsplit(") ", 1)[1].split()
        except FileNotFoundError:
            return None

    def alive(self):
        if os.name == "nt":
            if not self.handle:
                return False
            result = self.api.WaitForSingleObject(self.handle, 0)
            if result == 0x102:
                return True
            if result == 0:
                return False
            raise ctypes.WinError(ctypes.get_last_error())
        record = self._proc_record()
        return bool(record and self.identity == record[19] and record[0] not in ("Z", "X"))

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def _destination(output, database, destination):
    # Reject overlapping trees, not just a few conventional filenames. This also
    # protects an externally located database whose name resembles an artifact.
    if destination.is_relative_to(output) or output.is_relative_to(destination):
        raise ValueError("monitor destination must be separate from the program directory")
    for suffix in ("", "-wal", "-shm", "-journal"):
        source = Path(str(database) + suffix)
        if source.is_relative_to(destination) or destination.is_relative_to(source):
            raise ValueError("monitor destination must not contain the source database or sidecars")
    for name in ("configuration.json", ".program.lock", "state.json", "progress.json", "completion.json", "events.jsonl"):
        path = destination / name
        if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
            raise ValueError("monitor artifacts must not be symbolic or hard links")


def monitor_program(output, destination, *, months, cases, database=None, budget=48, interval=60,
                    _inspect=check_program, _probe=ProcessProbe, _sleep=time.sleep):
    """Inspect on month changes; never execute, restart, signal or resume the writer."""
    if type(months) is not int or months < 1 or type(cases) is not int or not 1 <= cases <= 26:
        raise ValueError("months must be positive and cases must be in 1..26")
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval must be finite and positive")
    output, destination = Path(output).resolve(), Path(destination).resolve()
    database = Path(database).resolve() if database else output / "shared.sqlite"
    _destination(output, database, destination)
    load_status = lambda: json.loads((output / "status.json").read_text(encoding="utf-8"))
    initial = load_status()
    configuration = {"output": str(output), "database": str(database), "months": months,
                     "cases": cases, "budget": budget, "run_started_at": initial["started_at"]}
    destination.mkdir(parents=True, exist_ok=True)
    with writer_lock(destination):
        config_path = destination / "configuration.json"
        if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != configuration:
            raise ValueError("monitor destination belongs to a different program configuration")
        atomic_json(config_path, configuration)
        state = {"schema": "gats-program-monitor-v1", "status": "watching", "monitor_pid": os.getpid(),
                 "started_at": now(), "configuration": configuration, "consecutive_errors": 0,
                 "completion_current": False}
        probe, expected_writer, checked_report = None, None, None

        def save(event=None):
            state["updated_at"] = now()
            atomic_json(destination / "state.json", state)
            if event:
                append_jsonl(destination / "events.jsonl", {"at": now(), "event": event,
                             "status": state["status"], "errors": state.get("errors", []),
                             "cells": state.get("cells"), "months_closed": state.get("months_closed")})

        save("started")
        try:
            while True:
                try:
                    status = load_status()
                    if status["started_at"] != configuration["run_started_at"]:
                        raise ValueError("program identity changed at the monitored output")
                    writer = (status["pid"], status.get("segments"))
                    if type(writer[0]) is not int or writer[0] <= 0:
                        raise ValueError("writer PID must be a positive integer")
                    if expected_writer is None:
                        probe = _probe(writer[0])
                        expected_writer = writer
                        state.update(writer_pid=writer[0], writer_segment=writer[1], writer_identity=probe.identity)
                    changed_writer = writer != expected_writer
                    # A PID might already have been reused before monitoring
                    # started. Creation after the last recorded heartbeat cannot
                    # be the writer that produced that heartbeat (seconds precision).
                    created_at = getattr(probe, "created_at", None)
                    reused_pid = (created_at is not None and "updated_at" in status and
                                  created_at >= datetime.fromisoformat(status["updated_at"]).timestamp() + 1)
                    alive = probe.alive() and not changed_writer and not reused_pid
                    state.update(writer_alive=alive, last_poll_at=now())
                    report_digest = hashlib.sha256((output / "report.json").read_bytes()).hexdigest()
                    if (checked_report != report_digest or state["consecutive_errors"] or not alive
                            or status.get("status") in ("complete", "stalled")):
                        result = _inspect(output, database, months=months, cases=cases, budget=budget)
                        atomic_json(destination / "progress.json", result)
                        if not result["checkpoint_valid"]:
                            raise ValueError("; ".join(result.get("errors", [])) or "checkpoint inspection failed")
                        checked_report = report_digest
                        state.update(status="watching", consecutive_errors=0, errors=[],
                                     checked_at=result["checked_at"], cells=result["cells"],
                                     months_closed=result["months_closed"], pending=result["pending"])
                        if result["complete"]:
                            atomic_json(destination / "completion.json", result)
                            state.update(status="complete", completion_current=True)
                            save("verified_complete")
                            return state
                        # Inspect before declaring death: a writer may have exited
                        # normally immediately after replacing its final report.
                        if not alive or status.get("status") == "stalled":
                            reason = ("writer changed" if changed_writer else "writer PID reused" if reused_pid
                                      else "writer exited" if not alive else "writer stalled")
                            state.update(status="interrupted", reason=reason)
                            save("interrupted")
                            return state
                        save("inspected")
                    else:
                        save()
                except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
                    state["consecutive_errors"] += 1
                    state.update(status="failed" if state["consecutive_errors"] >= 3 else "retrying", errors=[str(exc)])
                    save("inspection_error")
                    if state["status"] == "failed":
                        return state
                _sleep(interval)
        finally:
            if probe is not None:
                probe.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--database")
    parser.add_argument("--months", required=True, type=int)
    parser.add_argument("--cases", required=True, type=int)
    parser.add_argument("--budget", default=48, type=int)
    parser.add_argument("--interval", default=60, type=float)
    args = parser.parse_args(argv)
    try:
        state = monitor_program(args.output, args.destination, months=args.months, cases=args.cases,
                                database=args.database, budget=args.budget, interval=args.interval)
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        print(json.dumps({"status": "failed", "errors": [str(exc)]}))
        return 1
    print(json.dumps(state, indent=2))
    return {"complete": 0, "failed": 1, "interrupted": 2}[state["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
