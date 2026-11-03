# The long-horizon program run

Started November 2, 2026 at 13:52 UTC (8:52 AM local) as a detached background
process (`C:\Users\reese\gats-program\run.cmd`; a Windows scheduled task was
not permitted in that session), from `C:\Users\reese\gats_clean\gats2` at
master 70f0aa0, writing to `C:\Users\reese\gats-program`. The original
11.5-to-12-hour estimate was wrong: it came from a two-month catalog and did
not measure the cost of planning with all 95 months present.

```
python -m integrations.run_program run --months 95 --cases 2 --output C:/Users/reese/gats-program --database C:/Users/reese/gats-program/shared.sqlite --resume
```

## The task

Run the company for 95 months. Every month, two cases of each of the 48
reachable corporate workstreams must be completed and the month closed; the
close opens the next month. Workstreams depend on each other inside a case:
vendor security review before vendor onboarding before the PO before the
supplier invoice; invoice, expenses, payroll and bank reconciliation before the
month-end close; the close before the regulatory filing and the board book;
NDA and MSA before the enterprise deal; the deal before customer onboarding,
the renewal, the escalation and the return; the hire before the access
request; CAB before the patch; CAB and the continuity test before the database
migration; access, CAB and the patch before the SOC 2 evidence.

That is 95 monthly plans of 97 abstract steps (9,215 planned actions), each
`run:` step a full audited GATS episode on a fresh company system (about 9,120
episodes, roughly 65,000 guarded tool executions), all on one shared graph that
started from the corporate two-agent pass.

## How it works

- Level 1 creates the month's plan with MCTS over the abstract actions (96
  workstream tools plus 95 month-close tools in the catalog; 97 steps per
  completed month, search depth 104, 48 simulations per decision).
  Calibration on two months: planning 452.7 s then 403.1 s, execution of the
  96 cells 5.0 s then 5.4 s, 192/192 cells successful, month 2 with no
  exploration and no surprise. The plan is created from live truth, saved to
  `plans/mNNN.json`, then executes it step by step. A refusal triggers a replan
  from live truth; ten refusals in a month stall the program.
- Level 2 runs each workstream with the GATS loop of the corporate pass. The
  shared graph carries drift evidence from the corporate pass and every earlier
  month, so from the second case of month 1 on, repaired contracts replace
  exploration.
- Every abstract step appends to `records.jsonl` and rewrites `status.json`.
  Each workstream episode's full audit chain goes to `cells/mNNN.jsonl`.
  `report.json` gains one month report per closed month.

## Check on it

```
python -m integrations.run_program status --output C:/Users/reese/gats-program
Get-Content C:\Users\reese\gats-program\run.log -Tail 5
```

`status.json` shows the month, phase, step index, cells completed and chain
head. The repaired runtime also records its PID, completed planning searches,
model requests, and elapsed planning time after each search. Check the PID as
well as the timestamp: one search can itself take time. The original runtime
left the timestamp unchanged throughout planning.

## November 2 follow-up

At 18:14 UTC the original process was still planning month 4. Months 1-3
completed all 288 cells successfully, with valid audit chains and no exploration
or model surprises. Their measured planning times were 3953.1, 3713.9 and
3545.3 seconds; execution took 5.8, 5.0 and 6.2 seconds. That rate implies a
multi-day run, rather than the original estimate.

The isolated follow-up stops h-add propagation once every goal cost is settled.
A 95-month/two-case first-decision probe (two simulations, depth 104, alternating
baseline/current runs) returned identical complete search results and 7,727
model requests, taking median 12.745 seconds before and 6.656 after: 1.915x.
This is not a full-month measurement or a new completion-time estimate. The
actual run retains all 95 months, two cases, and 48 simulations per decision.

The same follow-up repairs lost prior cell summaries, repeated completed cells
after an interrupted journal append, and acceptance of corrupt audit records.
All 27 heuristic/program checks pass. The deep integration gate passes; the full
suite has 77 passing tests and the seven unchanged historical paper failures.
See `gats_mcts/FOLLOWUP-VERIFICATION.md` for commands and limitations.

A SQLite backup and hashed copies of the journals/plans/status/report are at
`C:/Users/reese/gats-program-backups/20261102T181410Z-before-resume`. Resume was
validated on a separate copy: all 288 cells retained, original monthly summaries
and abstract journal unchanged, all 3,461 graph observations retained, and no
graph integrity errors.

The repairs were committed as `2e125f9` and fast-forwarded into local master.
The original writer (PID 57996) was stopped at 18:18 UTC only after its checkpoint
matched that backup. A second validation after it stopped found the same 288
cells, three audit segments and 3,461 graph observations. The existing launcher
resumed the repaired runtime at 18:19:03 UTC as PID 39292, segment 2. Only the
unfinished month-4 planning was restarted; its original plan had not been saved.
At 18:20:37 UTC the new planner had completed two searches and 100,000 model
requests in 93.7 seconds. The report retained all 288 successful legacy cells and
the original three month summaries. No follow-up changes have been pushed.

### First full optimized month

Month 4 closed at 19:04:32 UTC, with 2720.3 seconds of planning (45.3 minutes)
and 9.0 seconds of execution. All 96 cells succeeded: 630 guarded executions,
zero explorations, zero model surprises, zero replans, and 32 observed deviations
from published contracts. Model queries were served by L1 30,667 times, L1r 1,346
times, and L2 four times. This measures reuse of learned deterministic workflows,
not general perfection or a new-domain learning curve.

| Month | Planning seconds | Execution seconds | Successful cells | Graph observations |
| --- | ---: | ---: | ---: | ---: |
| 1 (original runtime) | 3953.1 | 5.8 | 96/96 | 2007 |
| 2 (original runtime) | 3713.9 | 5.0 | 96/96 | 2734 |
| 3 (original runtime) | 3545.3 | 6.2 | 96/96 | 3461 |
| 4 (repaired runtime) | 2720.3 | 9.0 | 96/96 | 4188 |
| 5 (repaired runtime) | 3353.7 | 9.1 | 96/96 | 4914 |
| 6 (repaired runtime) | 3308.8 | 10.4 | 96/96 | 5642 |
| 7 (repaired runtime) | 3577.4 | 12.7 | 96/96 | 6370 |
| 8 (repaired runtime) | 3370.6 | 11.0 | 96/96 | 7097 |
| 9 (repaired runtime) | 3537.3 | 8.4 | 96/96 | 7823 |
| 10 (repaired runtime) | 3333.2 | 10.0 | 96/96 | 8550 |
| 11 (repaired runtime) | 2861.8 | 7.1 | 96/96 | 9277 |
| 12 (repaired runtime) | 2769.3 | 7.1 | 96/96 | 10004 |
| 13 (repaired runtime) | 2798.4 | 7.7 | 96/96 | 10731 |
| 14 (repaired runtime) | 2853.3 | 8.7 | 96/96 | 11457 |
| 15 (repaired runtime) | 3825.7 | 10.6 | 96/96 | 12184 |
| 16 (repaired runtime) | 3265.0 | 11.8 | 96/96 | 12911 |
| 17 (repaired runtime) | 3481.3 | 8.5 | 96/96 | 13638 |
| 18 (repaired runtime) | 3123.9 | 8.0 | 96/96 | 14365 |
| 19 (repaired runtime) | 2920.7 | 7.3 | 96/96 | 15092 |
| 20 (repaired runtime) | 2943.3 | 7.9 | 96/96 | 15819 |
| 21 (repaired runtime) | 2944.6 | 8.2 | 96/96 | 16546 |
| 22 (repaired runtime) | 2974.3 | 8.5 | 96/96 | 17273 |

At month 4's measured rate, the remaining 91 months would take approximately
69 hours from its close: `91 * (2720.3 + 9.0) / 3600 = 68.99`. This is a
conditional estimate from one optimized month, not a deadline. Machine load,
later-month costs, growing evidence and interruption can change the rate. The
earlier 1.915x first-decision probe is not a measured whole-program speedup.
Elapsed-run accounting still starts at 13:52:09 UTC and includes the abandoned
original month-4 planning, the deployment gap and resumed computation.

Read-only inspection at 19:30:16 UTC independently replayed 384 successful cells
and 388 abstract executions, and linked all 2,908 low-level plus abstract execution
records to matching graph provenance and transitions. The graph contained 51
catalogs, 5,856 states, 4,188 observations and 1,941 cached predictions, with no
integrity errors. The run was still planning month 5. Metrics absent from the
first three months' legacy cell receipts remain unavailable for independent
per-cell verification, even though their original monthly aggregates are retained.

Inspect without resuming or altering program evidence:

```powershell
py -3.13 -m integrations.check_program --output C:/Users/reese/gats-program --months 95 --cases 2 --json results/program-progress.json
```

The checker copies stable checkpoint bytes and takes a read-only SQLite backup
into memory. It validates the copy and records file/graph hashes. SQLite may
create its normal WAL/shared-memory coordination sidecars; inspection adds no
execution observations or program writes.

### Month 5 follow-up

Month 5 completed with all 96 cells successful, 629 guarded executions, zero
explorations/model surprises/replans and 32 declared-contract drift events.
Its 3353.7 seconds of planning (55.9 minutes) exceeded month 4's 45.3 minutes;
execution took 9.1 seconds. L1 served 30,685 predictions, L1r 1,346 and L2 four.
The one fewer execution came from task t45, case a (six actions versus seven
in month 4). The audit establishes successful completion, not a causal claim
about learning from that one-step difference.

Inspection on November 2 at 20:08 UTC validated all 480 completed cells, 485
abstract executions and their corresponding graph evidence. The same writer
continued into month 6. With 90 months remaining at month 5's close, the rates
observed in optimized months 4 and 5 imply approximately 68.2 to 84.1 hours
remaining. This two-observation range is neither a confidence interval nor a
completion guarantee. The new observation reinforces why the earlier 12-hour
estimate should not be used.

### Month 6: a newly encountered contract failure

Month 6 closed at 20:55:55 UTC on November 2 with all 96 cells successful,
631 guarded executions, zero exploration or monthly-plan repairs, one model surprise and
33 declared-contract drift events. Planning took 3308.8 seconds, execution
10.4 seconds; L1 served 30,688 predictions, L1r 1,349 and L2 five. The monitor
independently checked the new month at 20:56:16 UTC: all 576 cells successful,
582 abstract executions, 4,362 execution records matched to graph evidence,
5,642 total observations and zero integrity errors. Both processes survived
the preceding chat session and remained active while month 7 was planning.

The surprise was `t17` (NDA), case a, `send_for_esignature`. The published
contract promised `nda_signed`; the actual tool produced a no-op. This was
the first observed execution of that action, even though 88 earlier observations
existed elsewhere in the same task namespace. Earlier cases chose the working
wet-signature route. The failed action is observation row 4959, event
`program/t17/m006a/s2/4`, with audit hash
`4cd56a5a74cb3f6a5851c71d98798c1af5b2fda6ee9eb91f12869ff8b682475b`.

Historical reconstruction used a fresh in-memory graph containing only that
namespace's observations before row 4959. It reproduced the incorrect L1
prediction. After adding the actual no-op observation, the model quarantined
the contract and returned the exact no-op through L2. A different case marker
received no prediction: one observation did not establish a transferable repair.
The real episode recovered through `collect_wet_signature` and `file_in_clm`;
case b completed without a surprise. Evidence is saved in
`results/month6-surprise-analysis.json`. No live model or graph was modified.

Action coverage explains why successful repeated workflows are insufficient
evidence of model completeness. Excluding the abstract program namespace, the
corporate graph has observations for 330 of 385 declared task/action pairs
(85.7%). Of the 369 actions in reachable workflows, 322 are observed and 47
remain unobserved. There are 11 observed actions with only one observed pre-state;
319 have at least two. Case-marker differences count as distinct pre-states,
so these counts do not establish structurally varied domain coverage. See
`results/program-month6-action-coverage.json` for the missing-action inventory.
Follow-up coverage work belongs in a separately identified experiment; the
current long-run evidence and budgets remain unchanged.

### Months 7-13: another first-use failure, then stable completion

Month 13 closed at 03:07:48 UTC on November 3. All 1,248 episodes across the
13 closed months succeeded; their monthly reports total 8,190 guarded executions,
zero exploration steps and two model surprises (one each in months 6 and 7).
There were no monthly-plan repairs. The original writer and monitor continued
without restart, and the monitor validated every newly closed month. A fresh
inspection at 03:38 UTC checked 1,261 abstract executions, matched 9,451 total
execution records to graph evidence, and found zero integrity errors. The graph
contained 13,261 states, 10,731 observations and 1,905 cached predictions. Month
14 was planning; the 95-month completion check correctly returned 2, incomplete.

Month 7's surprise was t48 fleet procurement, case b, `register_vehicle`.
It was the first observation of this action, despite 142 earlier observations
of other actions in that task. Event `program/t48/m007b/s2/6` is graph row 6338,
with audit hash
`3632da992b9129bc01de51bd8646047ea54ee77811ce100ed7e68a5a567910c5`.
Historical replay using only prior observations reproduced L1's incorrect
`vehicle_registered` prediction. The actual action was a no-op. After recording
it, the model quarantined the published contract and supplied exact L2 no-op
evidence with support one; fresh case contexts remained unmodeled, without an
unsupported L1r repair. The episode completed using `register_in_person` and
`place_in_service`. All twelve t48 episodes in months 8-13 used the working
registration path and completed without surprises. No simulator-derived fact
was injected into the live graph, and no runtime settings were changed.

Action coverage rose to 331/385 corporate action pairs (86.0%). Reachable
workflows have 323/369 actions observed, leaving 46 unobserved. Twelve observed
actions have only one distinct pre-state, and 319 have at least two; these counts
still do not establish structural/state coverage. The late failures illustrate
the difference between goal completion and having tested every tool contract.

The last three completed months averaged 2817.1 seconds including execution
(47.0 minutes). If that rate persisted, 82 remaining months would take about
64.2 hours from month 13's close. This is conditional and does not exclude later
slowdowns, interruptions or additional surprises. Evidence is saved in
`results/program-month13-validation.json`,
`results/program-month13-action-coverage.json` and
`results/month7-surprise-analysis.json`.

Month 14 also completed all 96 cells: 629 guarded executions, zero exploration,
surprises or monthly-plan repairs, and 32 declared-contract drift events.
Planning took 2853.3 seconds and execution 8.7 seconds. The monitor's November 3
03:55:34 UTC inspection validated all 1,344 completed episodes, 1,358 abstract
executions and 10,177 linked execution records, with no integrity errors. The
graph contained 14,083 states and 11,457 observations. Writer and monitor
remained healthy while month 15 planned. Evidence:
`results/program-month14-validation.json`; the full 95-month run remains pending.

Months 15-17 each completed 96/96 cells and 630 guarded executions with zero
exploration, model surprises or monthly-plan repairs. Each recorded 32
declared-contract drift events. The November 3 06:52:49 UTC monitor inspection
validated all 1,632 completed episodes, 1,649 abstract executions and 12,358
linked execution records, with zero integrity errors. The graph held 16,552
states and 13,638 observations. Distinct observed corporate action pairs remained
331, so the additional evidence did not close the previously identified action
coverage gap. The original writer and monitor stayed active into month 18.
Evidence: `results/program-month17-validation.json`. The variation in planning
times remains a reason to treat earlier completion estimates as conditional.

Months 18-22 each completed 96/96 cells and 630 guarded executions with zero
exploration, model surprises or monthly-plan repairs; each recorded 32 declared
contract drift events. The November 3 11:02:00 UTC monitor inspection validated
2,112 successful episodes, 2,134 abstract executions and 15,993 linked execution
records without integrity errors. The graph contained 20,667 states and 17,273
observations. A read-only query confirmed that distinct observed corporate
actions remained 331. Both original processes remained healthy as month 23
planned. Evidence: `results/program-month22-validation.json`. The 95-month
acceptance remains pending; no runtime changes or intervention were needed.

### Read-only background monitor

`integrations.monitor_program` inspects immediately, then whenever the monthly
report changes. It polls every 60 seconds and checks again during finalization
or after writer exit. A retained process identity prevents PID reuse from being
mistaken for the original writer. Three consecutive inspection failures stop the
monitor with the errors preserved. It never starts, stops or resumes the writer.

```powershell
py -3.13 -m integrations.monitor_program --output C:/Users/reese/gats-program --destination C:/Users/reese/gats-program-monitor --months 95 --cases 2
```

All monitor artifacts stay outside the simulation directory. Its own OS lock
excludes a duplicate monitor, and its configuration binds it to the expected run.
`state.json` records its PID, writer identity and status; `progress.json` holds
the last inspection; `events.jsonl` retains inspection and error events.
`completion.json` is written only after the acceptance checker proves completion.
Check `state.json` for `status: complete` and `completion_current: true`; an old
completion file by itself does not establish current acceptance after a restart.

```powershell
Get-Content C:/Users/reese/gats-program-monitor/state.json
Get-Content C:/Users/reese/gats-program-monitor/progress.json
```

The monitor supplies inspection evidence across chat sessions. Final publication
still requires review of the full learning curve and the remaining historical
test failures. A failed monitor does not justify interrupting the simulation.

The verified helper was launched hidden on November 2 at 20:18:14 UTC from
`C:/Users/reese/gats-program-monitor/run.cmd`, using local commit `13852e2`.
Monitor PID 55980 (launcher 58036) retained writer PID 39292, segment 2.
Its initial inspection at 20:18:15 UTC found all 480 cells successful, 3,634
audit executions linked to graph evidence, 4,914 total observations and no
errors. State was `watching`, `completion_current` false; no completion artifact
was created. Search settings and the original simulation process were unchanged.

## If it stops

A detached process does not survive a reboot, and may not survive the session
that started it. Run `C:\Users\reese\gats-program\run.cmd` again (or register
it: `schtasks /create /tn GATS-Program /tr C:\Users\reese\gats-program\run.cmd /sc once /st 23:59`
then `schtasks /run /tn GATS-Program`). The launcher already passes
`--resume`: the program state is rebuilt from `records.jsonl`,
finished workstreams are not rerun, and the current month's plan is reused.
The repaired runtime validates configuration, every abstract chain segment,
state/action continuity, and every cell receipt before continuing. It rebuilds
the report from receipts and reuses completed cells. An observation committed
just before its journal append is recovered by its original source hash, without
counting it twice. Incomplete attempts use new segment-qualified event IDs.

New receipts include hashed cell summaries. Old receipts retain their recovered
success, execution, exploration and drift-event counts; unavailable per-cell
timing, model usage and surprise metrics are null. Original month summaries are
preserved. A month report interrupted after the close action can be recovered,
with unavailable timing and historical graph size left null.

Status, report, configuration and plans use atomic replacement; journal appends
are flushed before advancing. One OS lock permits only one writer per output
directory and releases automatically on process exit. A malformed or torn journal
is rejected for explicit recovery, rather than silently dropping evidence.

## When it is done

`report.json` has `status: complete`, 95 month reports with `chain_valid`
true, `integrity_errors` empty and every cell `success`. The month reports
give the learning curve: explorations and surprises per month, predictions
served by L1, L1r and L2, planning seconds, and the growing observation count.
`python -m gats_mcts inspect --database C:/Users/reese/gats-program/shared.sqlite`
validates the graph.

Require all completion criteria, including audit-to-graph correspondence:

```powershell
py -3.13 -m integrations.check_program --output C:/Users/reese/gats-program --months 95 --cases 2 --require-complete --json results/program-completion.json
```

Exit 0 means completed and verified, exit 2 means valid but incomplete, and exit 1
means invalid evidence. Without `--require-complete`, exit 0 means only that the
current checkpoint passes inspection. Do not treat a progress check as completion.

## Limits

Synthetic systems, simulated approvals, deterministic drift. The 95 months are
structurally identical, so the monthly plan is the same ordering problem each
time; the compute is real MCTS at width and depth 97, not a new problem each
month. The machine must stay awake for the run.
