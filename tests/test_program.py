"""A small program: dependencies ordered by the plan, three months, checkpoint and resume."""
import json
import pytest

from integrations.corporate_tasks import BY_ID
from integrations.run_program import DEPENDENCIES, run_program

SMALL = [BY_ID[t] for t in ("t29", "t41", "t01", "t02", "t17", "t45")]  # t29 -> t41 -> t01 -> t02


def ordered_by_dependencies(sequence):
    for position, name in enumerate(sequence):
        if name.startswith("run:"):
            _, task, case = name.split(":")
            for dependency in DEPENDENCIES.get(task, ()):
                needed = f"run:{dependency}:{case}"
                assert needed not in sequence or sequence.index(needed) < position, (needed, name)
    return True


def test_program_plans_dependencies_and_resumes_after_interruption(tmp_path):
    database = tmp_path / "shared.sqlite"
    full = run_program(3, 2, tmp_path / "full", database, workstreams=SMALL)
    assert full["status"] == "complete" and len(full["month_reports"]) == 3
    for month in (1, 2, 3):
        plan = json.loads((tmp_path / "full" / "plans" / f"m{month:03d}.json").read_text())
        assert len(plan["sequence"]) == 13 and plan["sequence"][-1] == f"close_month_{month:03d}"
        assert ordered_by_dependencies(plan["sequence"])
    assert all(c["success"] for c in full["cells"]) and len(full["cells"]) == 36
    assert full["integrity_errors"] == [] and all(m["chain_valid"] for m in full["month_reports"])
    # Month 1 meets the drift (two cases: the second already carries the first's
    # evidence); from month 2 on repaired contracts leave nothing to explore.
    first, second, third = full["month_reports"]
    assert first["divergences"] + first["explorations"] > 0
    assert second["divergences"] == 0 and second["explorations"] == 0 and second["served"]["L1r"] > 0
    assert third["divergences"] == 0 and third["explorations"] == 0
    # Step counts are not monotone: a tool nobody has run yet is still trusted on paper.

    # Interrupt after four abstract steps, then resume on a fresh process state.
    database2 = tmp_path / "shared2.sqlite"
    partial = run_program(2, 1, tmp_path / "part", database2, workstreams=SMALL, limit=4)
    assert partial["status"] == "running" and len(partial["cells"]) == 4
    status = json.loads((tmp_path / "part" / "status.json").read_text())
    assert status["month"] == 1 and status["index"] == 4
    resumed = run_program(2, 1, tmp_path / "part", database2, workstreams=SMALL, resume=True)
    assert resumed["status"] == "complete"
    records = [json.loads(l) for l in (tmp_path / "part" / "records.jsonl").read_text().splitlines()]
    plans = [json.loads((tmp_path / "part" / "plans" / f"m{m:03d}.json").read_text())["sequence"] for m in (1, 2)]
    assert [e["action"] for e in records] == plans[0] + plans[1]
    # The whole-run report retains the four original cells as well as the eight
    # newly executed ones. Action-journal equality above proves no work repeated.
    assert len(resumed["cells"]) == 12
    assert resumed["cells"][:4] == partial["cells"]
    assert all(m["cells"] == 6 for m in resumed["month_reports"])


@pytest.mark.parametrize('crash_after', [1, 4, 6])
def test_resume_recovers_completed_cell_before_abstract_journal_append(tmp_path, monkeypatch, crash_after):
    from integrations.core import AuditedRuntime
    from integrations.run_program import ProgramSystem
    output, database = tmp_path / 'crash', tmp_path / 'graph.sqlite'
    original = AuditedRuntime.step
    completed = []

    def crash_after_cell(runtime, name, approver, basis='plan'):
        result = original(runtime, name, approver, basis)
        if isinstance(runtime.sys, ProgramSystem) and name.startswith('run:'):
            completed.append(name)
            if len(completed) == crash_after:
                raise RuntimeError('crash after durable cell receipt')
        return result

    monkeypatch.setattr(AuditedRuntime, 'step', crash_after_cell)
    with pytest.raises(RuntimeError, match='durable cell'):
        run_program(1, 1, output, database, workstreams=SMALL)
    receipts_before = (output / 'cells' / 'm001.jsonl').read_text().splitlines()
    assert len(receipts_before) == crash_after
    import sqlite3
    with sqlite3.connect(database) as db:
        observations_before = db.execute("SELECT COUNT(*) FROM observations WHERE namespace='program'").fetchone()[0]
    assert observations_before == crash_after
    monkeypatch.setattr(AuditedRuntime, 'step', original)
    result = run_program(1, 1, output, database, workstreams=SMALL, resume=True)
    assert result['status'] == 'complete' and len(result['cells']) == 6
    receipts_after = (output / 'cells' / 'm001.jsonl').read_text().splitlines()
    assert len(receipts_after) == 6
    assert receipts_after[:crash_after] == receipts_before
    assert len({(c['month'], c['task'], c['case']) for c in result['cells']}) == 6
    with sqlite3.connect(database) as db:
        # Six workstreams and one close; recovery adds no duplicate evidence.
        assert db.execute("SELECT COUNT(*) FROM observations WHERE namespace='program'").fetchone()[0] == 7


def test_resume_rejects_changed_specification_and_corrupt_audit(tmp_path):
    output, database = tmp_path / 'partial', tmp_path / 'graph.sqlite'
    run_program(2, 1, output, database, workstreams=SMALL, limit=2)
    before = (output / 'records.jsonl').read_bytes()
    with pytest.raises(ValueError, match='configuration|contract differs'):
        run_program(3, 1, output, database, workstreams=SMALL, resume=True)
    assert (output / 'records.jsonl').read_bytes() == before
    entries = [json.loads(line) for line in before.splitlines()]
    entries[0]['record']['added'].append('forged')
    (output / 'records.jsonl').write_text('\n'.join(json.dumps(e) for e in entries)+'\n')
    with pytest.raises(ValueError, match='audit|chain'):
        run_program(2, 1, output, database, workstreams=SMALL, resume=True)


@pytest.mark.parametrize('months,cases', [(0, 1), (-1, 1), (1, 0), (1, 27)])
def test_invalid_program_size_rejected(tmp_path, months, cases):
    with pytest.raises(ValueError, match='months|cases'):
        run_program(months, cases, tmp_path / 'output', tmp_path / 'graph.sqlite', workstreams=SMALL)


def test_legacy_receipts_recover_counts_without_inventing_metrics(tmp_path):
    output, database = tmp_path / 'legacy', tmp_path / 'graph.sqlite'
    original = run_program(2, 1, output, database, workstreams=SMALL, limit=8)
    first_month = original['month_reports'][0]
    for path in (output / 'cells').glob('*.jsonl'):
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        for entry in entries:
            for key in ('summary', 'receipt_hash', 'segment'):
                entry.pop(key)
        path.write_text(''.join(json.dumps(e)+'\n' for e in entries))
    # The original live writer saved only month reports until final completion.
    report = json.loads((output / 'report.json').read_text())
    report.pop('cells')
    (output / 'report.json').write_text(json.dumps(report))
    (output / 'configuration.json').unlink()
    records_before = (output / 'records.jsonl').read_bytes()
    resumed = run_program(2, 1, output, database, workstreams=SMALL, resume=True)
    assert len(resumed['cells']) == 12 and all(c['success'] for c in resumed['cells'])
    assert resumed['month_reports'][0] == first_month
    for cell in resumed['cells'][:7]:
        assert cell['executions'] > 0 and cell['chain_valid']
        assert cell['seconds'] is None and cell['divergences'] is None
        assert all(v is None for v in cell['served'].values())
    assert resumed['month_reports'][1]['divergences'] is None
    assert (output / 'records.jsonl').read_bytes().startswith(records_before)


def test_close_receipt_recovers_month_report_after_crash(tmp_path, monkeypatch):
    import integrations.run_program as program
    output, database = tmp_path / 'close', tmp_path / 'graph.sqlite'
    original = program.atomic_json

    def crash_before_month_report(path, value):
        if path.name == 'report.json' and value.get('month_reports'):
            raise RuntimeError('crash after durable close')
        return original(path, value)

    monkeypatch.setattr(program, 'atomic_json', crash_before_month_report)
    with pytest.raises(RuntimeError, match='durable close'):
        run_program(1, 1, output, database, workstreams=SMALL)
    before = (output / 'records.jsonl').read_bytes()
    monkeypatch.setattr(program, 'atomic_json', original)
    result = run_program(1, 1, output, database, workstreams=SMALL, resume=True)
    assert result['status'] == 'complete' and len(result['month_reports']) == 1
    assert result['month_reports'][0]['cells'] == 6
    assert result['month_reports'][0]['seconds'] is None
    assert result['month_reports'][0]['chain_valid']
    assert (output / 'records.jsonl').read_bytes() == before


def test_retry_incomplete_cell_uses_distinct_observation_ids(tmp_path, monkeypatch):
    import sqlite3
    from integrations.core import AuditedRuntime
    from integrations.run_program import ProgramSystem
    output, database = tmp_path / 'incomplete', tmp_path / 'graph.sqlite'
    original = AuditedRuntime.step

    def crash_mid_cell(runtime, *args, **kwargs):
        result = original(runtime, *args, **kwargs)
        if not isinstance(runtime.sys, ProgramSystem):
            raise RuntimeError('crash mid cell')
        return result

    monkeypatch.setattr(AuditedRuntime, 'step', crash_mid_cell)
    with pytest.raises(RuntimeError, match='mid cell'):
        run_program(1, 1, output, database, workstreams=SMALL)
    with sqlite3.connect(database) as db:
        before = set(db.execute('SELECT namespace,event,source FROM observations'))
    assert len(before) == 1 and '/s1/' in next(iter(before))[1]
    monkeypatch.setattr(AuditedRuntime, 'step', original)
    result = run_program(1, 1, output, database, workstreams=SMALL, resume=True)
    assert result['status'] == 'complete' and result['integrity_errors'] == []
    with sqlite3.connect(database) as db:
        after = set(db.execute('SELECT namespace,event,source FROM observations'))
    assert before <= after and all('/s2/' in row[1] for row in after - before)


@pytest.mark.parametrize('target', ['cell_record', 'cell_summary', 'abstract_state', 'envelope', 'torn_receipt'])
def test_invalid_checkpoint_is_rejected_without_more_evidence(tmp_path, target):
    import sqlite3
    from integrations.core import _record_hash
    output, database = tmp_path / 'invalid', tmp_path / 'graph.sqlite'
    run_program(1, 1, output, database, workstreams=SMALL, limit=2)
    cell_path, records_path = output / 'cells' / 'm001.jsonl', output / 'records.jsonl'
    if target in ('cell_record', 'cell_summary', 'torn_receipt'):
        entries = [json.loads(line) for line in cell_path.read_text().splitlines()]
        if target == 'cell_record':
            entries[0]['records'][0]['added'].append('forged')
        elif target == 'cell_summary':
            entries[0]['summary']['seconds'] = -1000
        cell_path.write_text(''.join(json.dumps(e)+'\n' for e in entries)
                             + ('{"task":' if target == 'torn_receipt' else ''))
    else:
        entries = [json.loads(line) for line in records_path.read_text().splitlines()]
        if target == 'envelope':
            entries[0]['action'] = 'run:t45:a'
        else:
            # Re-sign a self-consistent chain containing a false transition:
            # hashes alone cannot establish execution/state continuity.
            entries[0]['record']['added'].append('forged')
            previous = 'GENESIS'
            for entry in entries:
                entry['record']['prev_hash'] = previous
                entry['record']['record_hash'] = _record_hash(previous, entry['record'])
                previous = entry['record']['record_hash']
        records_path.write_text(''.join(json.dumps(e)+'\n' for e in entries))
    before_files = {p: p.read_bytes() for p in (cell_path, records_path, output / 'status.json', output / 'report.json')}
    with sqlite3.connect(database) as db:
        before_count = db.execute('SELECT COUNT(*) FROM observations').fetchone()[0]
    with pytest.raises(ValueError, match='audit|receipt'):
        run_program(1, 1, output, database, workstreams=SMALL, resume=True)
    assert all(p.read_bytes() == data for p, data in before_files.items())
    with sqlite3.connect(database) as db:
        assert db.execute('SELECT COUNT(*) FROM observations').fetchone()[0] == before_count


def test_output_lock_excludes_second_process_and_releases(tmp_path):
    import subprocess
    import sys
    from integrations.program_checkpoint import writer_lock
    code = ('from pathlib import Path; import sys; '
            'from integrations.program_checkpoint import writer_lock; '
            '\nwith writer_lock(Path(sys.argv[1])): print("acquired")')
    with writer_lock(tmp_path):
        result = subprocess.run([sys.executable, '-c', code, str(tmp_path)], capture_output=True, text=True)
        assert result.returncode != 0 and 'active writer' in result.stderr
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == 'acquired'


def test_planning_progress_is_durable_and_does_not_execute(tmp_path, monkeypatch):
    from integrations.core import AuditedRuntime
    from integrations.run_program import ProgramSystem
    output, database = tmp_path / 'planning', tmp_path / 'graph.sqlite'
    original = AuditedRuntime.plan
    snapshots = []

    def inspect_progress(runtime, progress=None):
        if not isinstance(runtime.sys, ProgramSystem):
            return original(runtime, progress=progress)

        def inspect(count, result):
            progress(count, result)
            snapshots.append(json.loads((output / 'status.json').read_text()))
            assert runtime.sys.call_log == []

        return original(runtime, progress=inspect)

    monkeypatch.setattr(AuditedRuntime, 'plan', inspect_progress)
    run_program(1, 1, output, database, workstreams=SMALL)
    assert [s['planning_searches'] for s in snapshots] == list(range(1, 8))
    assert all(s['phase'] == 'planning' and s['planning_model_requests'] > 0 for s in snapshots)


def test_repaired_plan_suffix_is_saved_before_execution(tmp_path, monkeypatch):
    from integrations.core import AuditedRuntime
    output, database = tmp_path / 'repair', tmp_path / 'graph.sqlite'
    run_program(1, 1, output, database, workstreams=SMALL, limit=1)
    path = output / 'plans' / 'm001.json'
    plan = json.loads(path.read_text())
    # The persisted plan attempts the invoice before its remaining dependencies.
    assert plan['sequence'][0] == 'run:t29:a'
    plan['sequence'][1:] = ['run:t02:a', 'close_month_001']
    path.write_text(json.dumps(plan))
    original = AuditedRuntime.step
    calls = []

    def crash_after_repair(runtime, *args, **kwargs):
        calls.append(args[0])
        if len(calls) == 2:
            assert json.loads(path.read_text())['sequence'] != plan['sequence']
            raise RuntimeError('crash after saved repair')
        return original(runtime, *args, **kwargs)

    monkeypatch.setattr(AuditedRuntime, 'step', crash_after_repair)
    with pytest.raises(RuntimeError, match='saved repair'):
        run_program(1, 1, output, database, workstreams=SMALL, resume=True)
    monkeypatch.setattr(AuditedRuntime, 'step', original)
    result = run_program(1, 1, output, database, workstreams=SMALL, resume=True)
    assert result['status'] == 'complete' and len(result['cells']) == 6
    assert result['month_reports'][0]['repairs'] == 1


@pytest.mark.parametrize('boundary', ['before_abstract_observation', 'after_close_observation'])
def test_other_execution_journal_boundaries(tmp_path, monkeypatch, boundary):
    import sqlite3
    from integrations.core import AuditedRuntime
    from integrations.run_program import ProgramSystem
    output, database = tmp_path / 'boundary', tmp_path / 'graph.sqlite'
    original_cell, original_step = ProgramSystem._run_workstream, AuditedRuntime.step

    def crash_after_receipt(system, *args):
        original_cell(system, *args)
        raise RuntimeError('boundary crash')

    def crash_after_close(runtime, name, *args):
        result = original_step(runtime, name, *args)
        if isinstance(runtime.sys, ProgramSystem) and name.startswith('close_month'):
            raise RuntimeError('boundary crash')
        return result

    if boundary == 'before_abstract_observation':
        monkeypatch.setattr(ProgramSystem, '_run_workstream', crash_after_receipt)
    else:
        monkeypatch.setattr(AuditedRuntime, 'step', crash_after_close)
    with pytest.raises(RuntimeError, match='boundary crash'):
        run_program(1, 1, output, database, workstreams=SMALL)
    monkeypatch.setattr(ProgramSystem, '_run_workstream', original_cell)
    monkeypatch.setattr(AuditedRuntime, 'step', original_step)
    result = run_program(1, 1, output, database, workstreams=SMALL, resume=True)
    assert result['status'] == 'complete' and len(result['cells']) == 6
    assert len(result['month_reports']) == 1
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM observations WHERE namespace='program'").fetchone()[0] == 7


def test_atomic_snapshot_retains_previous_on_replace_failure(tmp_path, monkeypatch):
    from integrations import program_checkpoint as checkpoint
    path = tmp_path / 'status.json'
    checkpoint.atomic_json(path, {'phase': 'planning', 'searches': 1})
    previous = path.read_bytes()

    def fail_replace(*args):
        raise OSError('interrupted replacement')

    monkeypatch.setattr(checkpoint.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='interrupted replacement'):
        checkpoint.atomic_json(path, {'phase': 'executing'})
    assert path.read_bytes() == previous
    assert not list(tmp_path.glob('*.tmp'))
