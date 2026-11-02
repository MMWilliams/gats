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
