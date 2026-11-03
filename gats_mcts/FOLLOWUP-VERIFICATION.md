# Follow-up verification, November 2, 2026

Context: resume `.claude/HANDOFF.md` at master `7f8eaf1`. The live 95-month
program has completed months 1-3, 288/288 successful cells, and is planning
month 4. Planning took 3953.1, 3713.9 and 3545.3 seconds, versus the two-month
calibration's roughly seven minutes. Work is isolated in
`C:/Users/reese/gats-followup-20261102` until verified.

| Requirement or material risk | Source | Runnable check | Explicit pass criterion | Result/evidence |
| --- | --- | --- | --- | --- |
| Stop h-add propagation after all goal costs are settled, preserving values | Profile: 95-month shallow search 0.866s versus 0.106s for two months, same 310 predictions and action; nonnegative additive-cost invariant | `py -3.13 -m pytest tests/test_heuristic.py -q` | Values match independent fixed-point reference over generated finite domains and all state subsets; cheaper late producer and conjunctive goals remain correct | Four tests pass; 640 generated state/domain comparisons. The propagation regression failed before the edit (96 popped facts versus the expected two) |
| Meaningful improvement on the actual monthly configuration | Live program timing; unchanged MCTS budget and program specification | `py -3.13 -m integrations.profile_program --output results/program-profile.json` | Same first decision and search statistics, reduced measured work/time; no search limits relaxed | Exit 0. Two alternating probes at 2 simulations/depth 104, same 7727 model requests and all result fields. Median 12.745s reference, 6.656s optimized, 1.915x speedup. This is a first-decision probe, not a full-month timing |
| Resumed reports preserve completed cells without reexecution | Handoff requires every cell success; `report.json` must represent all 95 months, not only the latest process | `py -3.13 -m pytest tests/test_program.py -q` | Complete aggregate has months x cases x workstreams cells and correct unique actions; prior cell summaries persist | Passed: exact action-journal equality and all 12 cells retained, including original four summaries |
| Resume after cell completion but before its abstract journal append | Inferred checkpoint write-boundary risk in run_program | `py -3.13 -m pytest tests/test_program.py -q` | Completed cell recovered from durable journal without repeating low-level execution; interrupted attempts have distinct evidence IDs | Passed: crashes after cells 1, 4 and 6, before abstract observation, and after close observation. Exactly seven abstract observations for six cells plus close; original receipts unchanged |
| Reusable plans and checkpoints reject altered configuration/corrupt records | Existing resume contract, graph provenance integrity | `py -3.13 -m pytest tests/test_program.py -q` | Mismatched configuration or invalid audit chain raises before execution | Passed: original corrupt-hash regression plus re-signed false transition, altered envelope, cell audit and cell-summary corruption; evidence and snapshots unchanged on rejection |
| Legacy receipts and interrupted month closure remain reportable | Live receipts lack summaries; close action precedes month report write | `py -3.13 -m pytest tests/test_program.py -q` | Audit replay recovers counts, unavailable metrics remain null, prior month summaries survive and missing closed months are rebuilt | Passed: old receipt migration preserves prior month report exactly, uses null for missing metrics; close/report crash recovers closed month without new execution |
| Incomplete attempts, partial writes and concurrent writers do not corrupt checkpoints | Inferred process interruption and shared-output risks | `py -3.13 -m pytest tests/test_program.py -q` | Retry event IDs differ; damaged receipts/abstract continuity rejected before mutation; a second process cannot acquire the output lock | Passed: incomplete low-level evidence retained under s1 and new attempt under s2; torn JSONL rejected; separate Python process excluded by OS lock; failed atomic replacement retains original snapshot |
| Planning status and repaired plans are durable | Live status remains unchanged throughout hour-long planning; repair suffix previously only in memory | `py -3.13 -m pytest tests/test_program.py -q` | Search progress appears in atomic status snapshots; saved repair survives interruption | Passed: seven search snapshots before any action, repair saved before next execution and resumed after injected crash |
| Existing model, graph, runtime and research evidence | Existing full suite and frozen sources | `py -3.13 -m pytest tests -q -rN --tb=no --junitxml=results/followup-tests.xml`; `py -3.13 -m integrations.run_deep`; git diff of archived sources | No new failures; all deep gates pass; historical experiment bytes unchanged | Full suite exit 1: 77 passed, seven historical failures, zero skipped (84 collected, 23.7 s). Deep gate exit 0: ALL LAYERS PASSED, 136.8 s. No diff in experiments or paper; compileall and git diff --check exit 0 |
| Live continuation | Project handoff, 95 months x two cases | Back up SQLite and journals; exercise `run_program(95, 2, copy, copy/shared.sqlite, resume=True, limit=0)` on a separate copy, then resume live runtime and check status | Prior 288 cells preserved, program advances, no integrity errors; completion only when all 9120 cells succeed | Backup and isolated migration passed at 18:14 UTC: 288 successful cells, three identical month reports, unchanged abstract journal and 3,461 observations, no integrity errors. Same counts verified after stopping old PID 57996. Commit 2e125f9 merged locally; PID 39292 resumed at 18:19:03 UTC, segment 2, and completed two planning searches by 18:20:37. Full month/completion pending |

The legacy paper checks target frozen experiments and withdrawn numerical
contracts. They remain visible while this live-run correctness/performance work
takes priority; no discovery rules, assertions, or frozen sources are changed
to conceal them.

Size validation was added before any filesystem/database work: months must be
a positive integer, cases an integer in 1..26. Four boundary tests pass. The
original invalid-cases=27 regression was stopped while it actually planned a
26-case month, demonstrating the missing validation rather than waiting for an
unnecessarily long synthetic run.

Before repair, the targeted command reproduced all three defects: eight passes,
three failures (lost earlier cells, conflicting observation ID, corrupt audit
accepted). After repair, all 27 heuristic/program checks pass, including the new
write-boundary and legacy-format checks. The full-suite result above is on the
final runtime code. The deep gate exercises core.py and heuristic.py unchanged
since that gate ran; it does not exercise run_program (covered by the 23 program
checks).

The original immutable backup is
`C:/Users/reese/gats-program-backups/20261102T181410Z-before-resume`.
Its manifest contains file hashes; SQLite was copied through its backup API while
the live process remained in planning. Migration was exercised only on
`results/20261102T181410Z-before-resume`; the evidence is
`results/live-resume-validation.json`.
Copies of the JUnit report, profile and migration evidence are also in the main
checkout's `results`; `results/followup-deep-results.json` preserves this deep
gate's output. Deployment evidence is `results/live-resume-deployed.json`.

Manual review covered every changed runtime path and caller, the unchanged
48-simulation/search-depth-104 program budget, hash/source reconstruction,
synthetic replay boundaries, and frozen-source diffs. Receipt replay calls only
fresh deterministic CompanySystem fixtures and never records graph evidence.
Incomplete low-level attempts remain real observations but are not counted as
completed cells; the next segment retries them on a fresh sandbox. Torn journals
fail closed for explicit recovery. Power-loss durability and real external side
effect idempotency are outside this synthetic program's verified contract.

Overall repository conclusion: **failed verification**, due to the same seven
historical paper checks. The checkpoint and heuristic acceptance checks pass;
the 95-month run is not complete and its final acceptance remains pending.

## Completion inspection follow-up

The resumed writer completed month 4 at 19:04:32 UTC: 96 successful cells,
2720.3 seconds planning and 9.0 seconds execution. The next change adds a
read-only acceptance command; it does not alter the running planner or its
budgets. Checks below are established before implementation.

| Requirement or material risk | Source | Runnable check | Explicit pass criterion | Result/evidence |
| --- | --- | --- | --- | --- |
| Prove completion against the requested size, not a status label | HANDOFF: 95 months, 9120 unique successful cells, 9215 abstract executions | `py -3.13 -m pytest tests/test_program_check.py -q` | A completed small real program passes; partial runs, forged completion labels, missing cells/months and changed configuration cannot pass completion | Passed; 22 inspector checks, including real completed and interrupted programs, forged labels, missing reports and altered status counts |
| Check evidence and aggregate reports independently | HANDOFF audit/graph criterion; inferred risk of an internally valid graph missing journal provenance | Same test command | Sandbox replay validates all receipts and abstract chains; each execution links to a graph observation with matching source, action and state; altered reports or missing graph evidence fail | Passed; corrupt audit, plan, aggregates, source hashes, state facts and deleted observations all rejected |
| Inspect a live run without changing its evidence | Existing single-writer rule; active PID 39292 | Same test command; `py -3.13 -m integrations.check_program --output C:/Users/reese/gats-program --months 95 --cases 2 --json results/program-progress.json` | All existing evidence bytes unchanged; only SQLite coordination sidecars may be created, without new WAL transactions; snapshot instability rejected/retried, absent database not created; live result distinguishes progress from complete | Passed; evidence bytes unchanged, unstable snapshots and unsafe output destinations rejected. Live check passes with complete=false; adding --require-complete returns 2 |
| Retain honest legacy metrics and full-run timing | Existing legacy receipt contract; first optimized month | Same test command; review PROGRAM_RUN.md against report and plan files | Unknown legacy metrics remain unverified, no zeros invented; full-month measurement and conditional estimate distinguish probe speedup and interrupted computation | Passed; legacy unavailable metrics explicitly listed. Reviewed month-4 measurement and conditional 68.99-hour estimate; original start time and interrupted computation retained |
| Preserve existing runtime behavior and failed historical gates | Prior 77 passing / seven historical failures; no runtime edits | `py -3.13 -m pytest tests -q -rN --tb=no --junitxml=results/program-check-tests.xml`; `git diff --check` | No new failure, zero skipped, no edits to frozen experiments or runtime | Full suite exit 1: 99 passed, same seven historical failures, zero skipped, 106 collected, 42.295 s. compileall and diff --check pass. Runtime and frozen-source diffs empty |
| Stored models remain compatible with the actual workflow contracts | Independent review reproduced complete=true after changing the program catalog model version to -1 | `py -3.13 -m pytest tests/test_program_check.py -q` | Altered model policy or effects fail acceptance for both program and workstream catalogs; missing unstarted task catalogs remain allowed | Passed; six catalog mutation checks cover version, min_support and published effects in both program and task namespaces |

The first inspector test run had 14 passes and one failure: a strict directory
equality assertion rejected SQLite-created `-shm` and empty `-wal` files. SQLite's
[read-only WAL documentation](https://sqlite.org/wal.html#read_only_databases)
explicitly permits those sidecars. The revised check preserves every existing
byte, permits only these two new files, and requires any new WAL to be empty.
It does not permit changed journals, reports, database content or new transactions.
The initial live inspection passed: 384 successful cells, 388 abstract executions,
2,908 audited executions matched to graph evidence, 4,188 total observations,
zero errors. It correctly reports incomplete rather than claiming all 95 months.

Independent review also found that `--json` could overwrite a source database
outside the run directory. The CLI now rejects the database and its SQLite
sidecars as evidence destinations, with a regression that preserves source bytes.
Catalog compatibility now compares against fresh runtime catalogs in a separate
empty graph rather than trusting the stored catalog or only its action names.

Final live inspection at 19:37 UTC: checkpoint valid, complete=false, same 384
successful cells and 2,908 linked executions. `--require-complete` returned 2
(explicitly forwarded through PowerShell with `exit $LASTEXITCODE`). Evidence:
`results/program-progress.json`, including checkpoint hashes and graph digest
`d26f366fa4ee27e18fb7ed716223814065e7008164403402d01963afa9dfa987`.
The inspector's 22 targeted checks pass. The full suite remains **failed
verification** because of the seven unchanged historical failures; final 95-month
acceptance is pending. Prior deep-gate evidence remains applicable to unchanged
runtime code; it was not rerun for this standalone inspection command and docs.

## Background completion monitoring

The 95-month run remains active and takes multiple days at measured rates.
Repeated chat checks do not provide continued monitoring between sessions. Add
a separate read-only monitor that uses the existing inspector and records final
acceptance automatically. It must not restart, stop, or mutate the live writer.

| Requirement or material risk | Source | Runnable check | Explicit pass criterion | Result/evidence |
| --- | --- | --- | --- | --- |
| Validate each new month and final acceptance without executing work | HANDOFF completion goal and observed long runtime | `py -3.13 -m pytest tests/test_program_monitor.py -q` | Real interrupted/completed fixture inspected; final artifact only when the inspector proves complete; output/database/receipt bytes remain unchanged by monitoring | Passed as part of 25 monitor checks; real small completed/partial programs and unchanged existing evidence bytes |
| Completion status may precede final report | run_program final-write order; independent monitor review | Same test command | Monitor retries the final-write gap, performs a final inspection after writer exit, and does not claim completion from status alone | Passed; gap waits for inspector completion and exit forces one final inspection |
| Writer death, PID reuse, corrupt snapshots and duplicate monitors must be explicit | Existing single-writer rule and snapshot checker contract | Same test command | Retained process identity, no restart/kill; dead incomplete writer reports interruption; bounded inspection retries preserve errors; separate monitor OS lock rejects a second monitor | Passed; real Windows child-process handle and separate-process lock, PID/segment/reuse changes, missing/invalid PIDs, transient process-access error, three-error bound and retained event history |
| Separate artifacts cannot overwrite program evidence | Previous inspector output-path finding | Same test command | Monitor destination outside the live directory and source database/sidecars; configuration bound to output and expected run; evidence/state/log writes confined to monitor directory | Passed; overlapping directories/source database paths and another run's configuration rejected |
| Live detached monitoring continues outside the launch shell | User's ongoing detached run, HANDOFF monitoring step | Launch verified helper hidden; inspect monitor PID/state and initial evidence | Exactly one monitor, initial 480-cell check valid/incomplete, active writer PID unchanged; no runtime source changes | Launched hidden at 20:18:14 UTC, monitor PID 55980 / launcher 58036, original writer 39292 unchanged. Initial inspection valid/incomplete: 480 successful cells, 3634 linked executions, 4914 observations, no errors or completion artifact. Full-run completion remains pending |
| Preserve existing gates | Prior 99 passing / seven historical failures | `py -3.13 -m pytest tests -q -rN --tb=no --junitxml=results/program-monitor-tests.xml`; `git diff --check` | No new failure or skipped tests, archived/runtime sources unchanged | Exit 1: 124 passed, same seven historical failures, zero skipped, 131 collected, 35.112 s. compileall and diff --check pass; running runtime and archived-source diffs empty |

Review caught assignment of the retained writer identity before process-probe
creation succeeded. Assignment now happens after successful creation; a regression
checks retry after a temporary process-access error. The first targeted run had
a test-helper cleanup error (double communicate on an already-closed child pipe);
the helper was corrected and all 25 targeted checks pass. Windows process identity
and lock exclusion were exercised with real subprocesses; Linux /proc support
is implemented but untested on this Windows host.

The monitor code was committed as `13852e2` and fast-forwarded to local master.
The original writer's code/settings and process were unchanged. Its launcher is
`C:/Users/reese/gats-program-monitor/run.cmd`; inspection/state/event artifacts
are in that separate directory. A detached helper is not a registered scheduled
task and is not promised to survive reboot. Overall repository conclusion is
still **failed verification** because of the seven historical tests; monitor
checks pass and the 95-month acceptance is still pending.

## Month 6 evidence review

At 21:32 UTC on November 2, the existing acceptance command with
`--require-complete --json results/program-month6-validation.json` returned 2:
576 successful cells, six closed months, 582 abstract executions, 4362 linked
execution records, 5642 graph observations, no integrity errors, incomplete.
The monitor had already checked month 6 at 20:56:16 UTC and both original
processes remained alive in the following chat session.

One new surprise was diagnosed by rebuilding only the t17 namespace in a fresh
in-memory graph with observations strictly before row 4959. Before that row,
`send_for_esignature` had zero observations (88 other observations in the
namespace), and L1 incorrectly predicted `nda_signed`. After the actual no-op
observation, exact L2 reproduced the no-op, the published contract was quarantined,
and a new case received no prediction rather than an unsupported repair. The
episode recovered with a wet signature and finished successfully. An independent
read-only review corroborated the receipt, history and source hash. Saved evidence:
`results/month6-surprise-analysis.json`.

A separate read transaction counted distinct namespace/action pairs against
stored public catalogs: 330/385 corporate actions observed; reachable workflows
322/369; 319 actions with at least two distinct pre-states, 11 with one. This
does not measure exhaustive state coverage or structural domain variation.
The full missing-action inventory is in
`results/program-month6-action-coverage.json`. Review also corrected the backlog:
B learned t22's drift; t17's first observed failure occurred in month 6a.

Only documentation/backlog changed in this follow-up. No runtime, monitor,
test or frozen research source was modified; no new test suite was warranted.
The last full-suite result remains 124 passed and seven historical failures;
the full 95-month run remains pending. These findings give no basis to claim
perfect model coverage or to inject simulator knowledge into the live graph.

## Months 7-13 evidence review

At 03:38 UTC on November 3, the unchanged completion checker returned 2 with
`--require-complete --json results/program-month13-validation.json`: checkpoint
valid, 1248 successful cells, 13 closed months, 1261 abstract executions,
9451 linked execution records, 10731 observations and zero integrity errors.
The original writer/monitor processes remained alive, and monitor events show
each newly closed month inspected without error. Completion of all 95 months
remains pending.

Independent read-only review and a fresh in-memory reconstruction confirmed
the month-7 t48/register_vehicle surprise: graph row 6338 was that action's
first observation, with 142 earlier observations of other t48 actions. L1
predicted vehicle_registered; actual execution was a no-op. Adding only that
observation quarantined the L1 contract, produced exact L2 no-op evidence with
support one, and left fresh contexts unmodeled. The real episode recovered via
register_in_person. Subsequent twelve t48 episodes through month 13 succeeded
on that working path, with no surprises. Historical reconstruction asserted
zero earlier action observations, the L1 mismatch, quarantine, exact L2 and
fresh-context abstention; all assertions passed. Evidence:
`results/month7-surprise-analysis.json`.

A separate read transaction measured 331/385 corporate actions observed and
323/369 among reachable workflows. Twelve observed actions have one distinct
pre-state; 319 have at least two. The inventory is saved in
`results/program-month13-action-coverage.json`. Documentation/backlog were
updated; no implementation or test source changed. Prior full-suite evidence
(124 passes, seven historical failures) remains applicable and remains a failed
repository gate. No new test run or live intervention was necessary.
