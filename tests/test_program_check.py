"""Acceptance checks must reject plausible false completion claims."""
import json
import sqlite3

import pytest

from integrations import check_program as inspector
from integrations.corporate_tasks import BY_ID
from integrations.run_program import run_program

SMALL = [BY_ID[t] for t in ("t29", "t41", "t01")]


def build(tmp_path, *, limit=None):
    output, database = tmp_path / "run", tmp_path / "shared.sqlite"
    run_program(2, 1, output, database, workstreams=SMALL, limit=limit)
    return output, database


def inspect(output, database):
    return inspector.check_program(output, database, months=2, cases=1, workstreams=SMALL)


def test_complete_run_replayed_and_linked_without_source_mutation(tmp_path):
    output, database = build(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = inspect(output, database)
    assert result["checkpoint_valid"] and result["complete"]
    assert result["errors"] == result["pending"] == []
    assert (result["months_closed"], result["cells"], result["successes"], result["abstract_executions"]) == (2, 6, 6, 8)
    records = [json.loads(line)["record"] for line in (output / "records.jsonl").read_text().splitlines()]
    for path in (output / "cells").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            records.extend(json.loads(line)["records"])
    assert result["graph_linked_executions"] == sum(r["type"] == "execution" for r in records)
    assert result["legacy_metrics_not_independently_verifiable"] == []
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert all(after[p] == content for p, content in before.items())
    # SQLite documents that mode=ro on a WAL database may create these sidecars.
    # Preserve the stronger evidence invariant: no existing byte changes, no
    # new transaction in the WAL, and no new files other than SQLite coordination.
    assert after.keys() - before.keys() <= {database.with_name(database.name + suffix)
                                           for suffix in ("-wal", "-shm")}
    new_wal = database.with_name(database.name + "-wal")
    if new_wal in after and new_wal not in before:
        assert after[new_wal] == b""


def test_partial_run_is_valid_but_never_complete(tmp_path):
    output, database = build(tmp_path, limit=2)
    result = inspect(output, database)
    assert result["checkpoint_valid"] and not result["complete"]
    assert result["cells"] == 2 and result["months_closed"] == 0
    assert result["expected"]["cells"] == 6 and result["pending"]
    for name in ("status.json", "report.json"):
        path = output / name
        data = json.loads(path.read_text())
        data["status"] = "complete"
        path.write_text(json.dumps(data))
    result = inspect(output, database)
    assert not result["checkpoint_valid"] and not result["complete"]
    assert "completion label contradicts the replayed program state" in result["errors"]


@pytest.mark.parametrize("target", ["cells", "month", "executions", "layer_usage", "plan", "audit", "status"])
def test_saved_claims_cannot_substitute_for_evidence(tmp_path, target):
    output, database = build(tmp_path)
    if target in ("plan", "audit"):
        if target == "plan":
            path = output / "plans" / "m001.json"
            value = json.loads(path.read_text())
            value["sequence"] = value["sequence"][::-1]
            path.write_text(json.dumps(value))
        else:
            path = output / "records.jsonl"
            values = [json.loads(line) for line in path.read_text().splitlines()]
            values[0]["record"]["added"].append("forged")
            path.write_text("".join(json.dumps(v) + "\n" for v in values))
            with pytest.raises(ValueError, match="audit"):
                inspect(output, database)
            return
    else:
        path = output / ("status.json" if target == "status" else "report.json")
        value = json.loads(path.read_text())
        if target == "status":
            value["cells"] -= 1
        elif target == "cells":
            value["cells"].pop()
        elif target == "month":
            value["month_reports"].pop()
        elif target == "executions":
            value["month_reports"][0]["executions"] += 1
        else:
            value["month_reports"][0]["served"]["L1"] += 1
        path.write_text(json.dumps(value))
    result = inspect(output, database)
    assert not result["checkpoint_valid"] and not result["complete"] and result["errors"]


@pytest.mark.parametrize("mutation", ["source", "delete", "state"])
def test_graph_integrity_and_audit_links_are_both_required(tmp_path, mutation):
    output, database = build(tmp_path)
    with sqlite3.connect(database) as db:
        if mutation == "source":
            db.execute("UPDATE observations SET source='forged' WHERE rowid=(SELECT MIN(rowid) FROM observations)")
        elif mutation == "delete":
            db.execute("DELETE FROM observations WHERE rowid=(SELECT MIN(rowid) FROM observations)")
        else:
            db.execute("UPDATE states SET facts='[\"forged\"]' WHERE rowid=(SELECT MIN(rowid) FROM states)")
    result = inspect(output, database)
    assert not result["checkpoint_valid"] and not result["complete"]
    assert any("missing matching graph evidence" in error for error in result["errors"])
    if mutation == "state":
        assert "state hash mismatch" in result["errors"]


def test_expected_configuration_is_not_inferred_from_checkpoint(tmp_path):
    output, database = build(tmp_path)
    with pytest.raises(ValueError, match="requested acceptance criteria"):
        inspector.check_program(output, database, months=3, cases=1, workstreams=SMALL)
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        inspect(output, missing)
    assert not missing.exists()


@pytest.mark.parametrize("namespace", ["program", "t29"])
@pytest.mark.parametrize("mutation", ["version", "min_support", "effect"])
def test_graph_catalog_must_match_runtime_policy_and_published_contracts(tmp_path, namespace, mutation):
    output, database = build(tmp_path)
    with sqlite3.connect(database) as db:
        catalog = json.loads(db.execute("SELECT body FROM catalogs WHERE namespace=?", (namespace,)).fetchone()[0])
        if mutation == "effect":
            name = next(iter(catalog["contracts"]))
            catalog["contracts"][name]["effect"]["add"].append("forged_effect")
        else:
            catalog["model"][mutation] = -1
        db.execute("UPDATE catalogs SET body=? WHERE namespace=?", (json.dumps(catalog), namespace))
    result = inspect(output, database)
    assert not result["checkpoint_valid"] and not result["complete"]
    assert f"graph catalog differs from runtime contracts or policy: {namespace}" in result["errors"]


def test_legacy_receipts_do_not_invent_unavailable_measurements(tmp_path):
    output, database = build(tmp_path)
    for path in (output / "cells").glob("*.jsonl"):
        values = [json.loads(line) for line in path.read_text().splitlines()]
        for value in values:
            for key in ("summary", "receipt_hash", "segment"):
                value.pop(key)
        path.write_text("".join(json.dumps(value) + "\n" for value in values))
    run_program(2, 1, output, database, workstreams=SMALL, resume=True, limit=0)
    result = inspect(output, database)
    assert result["checkpoint_valid"] and result["complete"]
    assert result["legacy_metrics_not_independently_verifiable"] == [
        f"month {month}: {key}" for month in (1, 2)
        for key in ("divergences", "served L1", "served L1r", "served L2")]


def test_snapshot_rejects_files_that_keep_changing(tmp_path, monkeypatch):
    output, database = build(tmp_path)
    original = inspector._files

    def changing_files(folder):
        path = folder / "status.json"
        status = json.loads(path.read_text())
        status["counter"] = status.get("counter", 0) + 1
        path.write_text(json.dumps(status))
        return original(folder)

    monkeypatch.setattr(inspector, "_files", changing_files)
    with pytest.raises(ValueError, match="changed during inspection"):
        inspect(output, database)


def test_completion_cli_exit_code_and_safe_evidence_destination(tmp_path, capsys):
    output, database = tmp_path / "run", tmp_path / "shared.sqlite"
    run_program(95, 2, output, database, limit=0)
    evidence = tmp_path / "inspection.json"
    argv = ["--output", str(output), "--database", str(database), "--months", "95", "--cases", "2"]
    assert inspector.main(argv + ["--require-complete", "--json", str(evidence)]) == 2
    assert not json.loads(evidence.read_text())["complete"]
    assert inspector.main(argv) == 0
    with pytest.raises(SystemExit) as exc:
        inspector.main(argv + ["--json", str(output / "report.json")])
    assert exc.value.code == 2
    before = database.read_bytes()
    for suffix in ("", "-wal", "-shm", "-journal"):
        with pytest.raises(SystemExit) as exc:
            inspector.main(argv + ["--json", str(database) + suffix])
        assert exc.value.code == 2
    assert database.read_bytes() == before
