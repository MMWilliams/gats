"""Durable program files and validation of synthetic workstream receipts."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .core import state_hash, verify_chain
from .corporate_tasks import instance

LAYERS = ("L1", "L1r", "L2")


def atomic_json(path, value):
    """Readers see either the old complete snapshot or the new one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_jsonl(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path):
    if not path.exists():
        return []
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (ValueError, UnicodeError) as exc:
        # A torn final append needs explicit recovery, never silent deletion of evidence.
        raise ValueError(f"invalid audit journal: {path}") from exc


@contextmanager
def writer_lock(output):
    """OS lock is released on process death; the persistent file is not ownership."""
    path = Path(output) / ".program.lock"
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"program output already has an active writer: {output}") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def receipt_hash(receipt):
    body = {k: v for k, v in receipt.items() if k != "receipt_hash"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_chain(records):
    try:
        valid = verify_chain(records) and all(r["seq"] == i for i, r in enumerate(records))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid audit chain") from exc
    if not valid:
        raise ValueError("invalid audit chain")


def check_pre_state(record, system):
    tool = system.tools.get(record["action"])
    if tool is None or record["company"] != system.company_id:
        raise ValueError("invalid audit action or company")
    if record["pre_state"] != state_hash(system.observe()):
        raise ValueError("invalid audit state continuity")
    missing = tool.preconditions - system.observe()
    if record["type"] == "execution":
        if missing or record["preconditions"] != sorted(tool.preconditions):
            raise ValueError("invalid audit execution preconditions")
    elif record["type"] == "refusal":
        if not missing or record["missing_preconditions"] != sorted(missing):
            raise ValueError("invalid audit refusal")
    elif record["type"] == "checkpoint_blocked":
        if missing or tool.name not in system.human_gated:
            raise ValueError("invalid audit checkpoint")
    else:
        raise ValueError("invalid audit record type")
    return tool


def check_delta(record, before, after):
    if (record["added"] != sorted(after - before)
            or record["removed"] != sorted(before - after)
            or record["post_state"] != state_hash(after)):
        raise ValueError("invalid audit execution delta or post-state")


def cell_summary(receipt, month, task):
    """Replay on an isolated deterministic sandbox, never on the shared graph."""
    try:
        records, case = receipt["records"], receipt["case"]
        check_chain(records)
        fresh = instance(task, f"m{month:03d}{case}")
        for record in records:
            check_pre_state(record, fresh)
            if record["type"] == "execution":
                before = fresh.observe()
                fresh.call(record["action"])
                check_delta(record, before, fresh.observe())
        recovered = {
            "month": month, "task": task.id, "case": case,
            "success": task.goal <= fresh.observe(),
            "executions": sum(r["type"] == "execution" for r in records),
            "explorations": sum(r.get("basis") == "exploration" for r in records),
            "drift_events": sum(bool(r.get("drift")) for r in records), "chain_valid": True,
        }
        if "summary" in receipt or "receipt_hash" in receipt:
            if receipt.get("receipt_hash") != receipt_hash(receipt):
                raise ValueError("invalid cell receipt hash")
            summary = receipt["summary"]
            if any(summary[key] != value for key, value in recovered.items()):
                raise ValueError("cell summary disagrees with audit replay")
            if summary["success"] != (summary["status"] == "goal_reached"):
                raise ValueError("cell status disagrees with audit replay")
            return summary
        # Old receipts never saved model usage, surprises or wall time. Preserve
        # the facts that the audit establishes; unavailable does not mean zero.
        return dict(recovered, status="goal_reached" if recovered["success"] else "recovered_unsuccessful",
                    divergences=None, served={layer: None for layer in LAYERS},
                    retrieved_from_graph=None, seconds=None, metrics_source="legacy_audit")
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid cell audit receipt") from exc
