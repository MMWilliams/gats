# The long-horizon program run

Started November 2, 2026 at 13:52 UTC (8:52 AM local) as a detached background
process (`C:\Users\reese\gats-program\run.cmd`; a Windows scheduled task was
not permitted in that session), from `C:\Users\reese\gats_clean\gats2` at
master 70f0aa0, writing to `C:\Users\reese\gats-program`. The original
11.5-to-12-hour estimate was wrong: it came from a two-month catalog and did
not measure the cost of planning with all 95 months present. It finished
November 6 at 02:49 UTC, about 85 hours after the original start; see
"Final result: 95 months complete" at the end.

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
| 23 (repaired runtime) | 3052.7 | 9.9 | 96/96 | 18000 |
| 24 (repaired runtime) | 2491.7 | 6.7 | 96/96 | 18727 |
| 25 (repaired runtime) | 2182.5 | 8.0 | 96/96 | 19454 |
| 26 (repaired runtime) | 2273.9 | 8.5 | 96/96 | 20181 |
| 27 (repaired runtime) | 2150.1 | 6.5 | 96/96 | 20908 |
| 28 (repaired runtime) | 2863.3 | 8.9 | 96/96 | 21634 |
| 29 (repaired runtime) | 3284.0 | 11.5 | 96/96 | 22361 |
| 30 (repaired runtime) | 3181.7 | 10.8 | 96/96 | 23088 |
| 31 (repaired runtime) | 3417.6 | 11.2 | 96/96 | 23814 |
| 32 (repaired runtime) | 3405.0 | 12.9 | 96/96 | 24540 |
| 33 (repaired runtime) | 3416.9 | 13.1 | 96/96 | 25266 |
| 34 (repaired runtime) | 3666.8 | 9.4 | 96/96 | 25993 |
| 35 (repaired runtime) | 3892.8 | 10.3 | 96/96 | 26719 |
| 36 (repaired runtime) | 3515.3 | 9.2 | 96/96 | 27446 |
| 37 (repaired runtime) | 2791.5 | 7.9 | 96/96 | 28173 |
| 38 (repaired runtime) | 2746.0 | 9.0 | 96/96 | 28900 |
| 39 (repaired runtime) | 2484.3 | 10.2 | 96/96 | 29627 |
| 40 (repaired runtime) | 2615.0 | 11.3 | 96/96 | 30354 |
| 41 (repaired runtime) | 2724.7 | 14.4 | 96/96 | 31081 |
| 42 (repaired runtime) | 3649.7 | 15.6 | 96/96 | 31808 |
| 43 (repaired runtime) | 4079.6 | 16.2 | 96/96 | 32535 |
| 44 (repaired runtime) | 4307.1 | 10.9 | 96/96 | 33262 |
| 45 (repaired runtime) | 3507.7 | 12.5 | 96/96 | 33989 |
| 46 (repaired runtime) | 3140.1 | 9.3 | 96/96 | 34716 |
| 47 (repaired runtime) | 2973.9 | 10.4 | 96/96 | 35443 |
| 48 (repaired runtime) | 3554.6 | 9.3 | 96/96 | 36170 |
| 49 (repaired runtime) | 3576.6 | 10.0 | 96/96 | 36896 |
| 50 (repaired runtime) | 4062.6 | 13.2 | 96/96 | 37622 |
| 51 (repaired runtime) | 3158.3 | 10.9 | 96/96 | 38348 |
| 52 (repaired runtime) | 2891.4 | 9.7 | 96/96 | 39075 |
| 53 (repaired runtime) | 3162.5 | 12.4 | 96/96 | 39802 |
| 54 (repaired runtime) | 3990.4 | 13.4 | 96/96 | 40529 |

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

### Months 23-41: continued completion without new surprises

The November 4 02:53:05 UTC acceptance check validated 41 closed months,
3,936 successful cells, 3,977 abstract executions and 29,801 graph-linked
execution records, with zero integrity errors. The graph contained 36,299
states, 31,081 observations and 1,905 cached predictions. The checker returned
2 with `--require-complete`: this checkpoint is valid, but the 95-month goal
is incomplete. Evidence: `results/program-month41-validation.json`.

Months 23-41 added 1,824 successful cells and 11,965 guarded executions.
Every month had zero exploration, model surprises or monthly-plan repairs,
and 32 declared-contract drift events. Across all 41 months the reports total
25,824 guarded executions and the same two model surprises from months 6 and 7.
Repeated workflow completion still does not establish exhaustive action or
context coverage; no new action-coverage measurement was taken this review.

Writer PID 39292 and monitor PID 55980 remained active without restart;
month 42 was planning and the monitor reported zero consecutive errors.
At inspection, 37.0 hours had elapsed from the original November 2 start,
including abandoned planning and the deployment gap. The last three months
averaged 2,620.0 seconds including execution (43.7 minutes). At that rate,
54 months would take about 39.3 hours from month 41's close. This is conditional;
the full-run learning curve and final elapsed timing remain pending.

Month 42 also completed all 96 cells with 630 guarded executions, zero
exploration/model surprises/monthly-plan repairs, and 32 contract drift events.
Planning took 3649.7 seconds and execution 15.6 seconds. A fresh November 4
04:48:50 UTC check validated 4,032 successes, 4,074 abstract executions and
30,528 graph-linked records without integrity errors. The graph held 37,122
states and 31,808 observations. The monitor independently accepted month 42
at 03:42:29 UTC. Both processes remained active while month 43 planned.
Evidence: `results/program-month42-validation.json`; `--require-complete`
returned 2, valid but incomplete. The latest three closed months averaged
3010.2 seconds including execution: conditionally 44.3 hours for the remaining
53 months from month 42's close. Planning variation continues; this is not a
deadline. The original start remains the basis for final elapsed accounting.

Month 43 completed the same 96/96 cells and 630 guarded executions, again with
zero exploration, surprises or monthly-plan repairs and 32 drift events.
Planning took 4079.6 seconds and execution 16.2 seconds. The November 4
04:50:40 UTC monitor inspection validated 4,128 successes, 4,171 abstract
executions and 31,255 graph-linked records, with zero integrity errors. The
graph contained 37,945 states and 32,535 observations. Evidence:
`results/program-month43-validation.json` (preserved monitor snapshot).
At 05:02 UTC both processes were healthy and month 44 was planning. No runtime
settings or sources were changed; the 95-month acceptance remains pending.

Month 44 completed all 96 cells and 630 guarded executions, with zero exploration,
model surprises or monthly-plan repairs and 32 drift events. Planning took
4307.1 seconds and execution 10.9 seconds. L1 served 30,497 predictions, L1r
1,343 and L2 four. The November 4 06:02:50 UTC monitor inspection validated
4,224 successes, 4,268 abstract executions and 31,982 graph-linked records, with
zero integrity errors. The graph had 38,768 states, 33,262 observations and 1,905
cached predictions. Evidence: `results/program-month44-validation.json`
(preserved monitor snapshot). At 06:05 UTC both processes were healthy and
month 45 was planning. No live runtime source or configuration changed.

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

### November 4 accepted checkpoint: month 49

The read-only monitor accepted 49 closed months at 10:42:18 UTC: 4,704 successful
cells, 4,753 abstract executions and 35,616 graph-linked execution records, with
zero integrity errors. The graph had 42,882 states, 36,896 observations and 1,905
predictions. Month 49 used 3,576.6 planning seconds and 10.0 execution seconds;
all 96 cells passed with 629 guarded executions, zero exploration/surprises/
repairs, 32 drift events, and model service counts L1 30,543, L1r 1,352, L2 four.
All 49 timing rows match the preserved monitor acceptance snapshot at
`results/program-month49-validation.json`. The writer is still planning month 50;
this is progress acceptance, not completion. The original two known surprises
remain the only ones through month 49. No source, configuration, budgets or
program output were changed for this inspection.

### November 4 accepted checkpoint: month 54

The read-only monitor accepted 54 closed months at 15:31:54 UTC: 5,184 successful
cells, 5,238 abstract executions and 39,249 graph-linked records, with zero
integrity errors. The graph had 46,995 states, 40,529 observations and 1,905
predictions. Month 54 used 3,990.4 planning seconds and 13.4 execution seconds;
all 96 cells passed with 630 guarded executions, zero exploration/surprises/
repairs, 32 drift events and model service L1 30,509, L1r 1,345, L2 four.
All 54 timing rows match results/program-month54-validation.json. The writer is
still planning month 55; this is accepted progress, not completion. No live source,
configuration, budgets or program output was changed by this inspection.

## Final result: 95 months complete

The writer (PID 39292, segment 2) closed month 95 at 02:49:11 UTC on November 6
and exited 0; the read-only monitor confirmed `completion_current: true` at
02:50:26 UTC. The completion gate, run December 2, returned exit 0:

```powershell
py -3.13 -m integrations.check_program --output C:/Users/reese/gats-program --months 95 --cases 2 --require-complete --json results/program-completion.json
```

- 95 closed months, every `chain_valid`; 9,120 of 9,120 cells successful;
  9,215 abstract executions in 95 audit segments; zero integrity errors, zero
  pending cells.
- 69,050 graph-linked guarded executions. Final graph: 51 catalogs, 80,732
  states, 70,330 observations, 1,905 cached predictions; graph SHA-256
  `31c62c9c29a1981102f97d80cbffe660794b6efe0b80e194c5d3c5eddc510ee1`.
- Twelve legacy metrics (divergences and L1/L1r/L2 service counts for months
  1-3) predate hashed cell summaries and are retained as recorded, not
  independently verified; the checker lists them.

Learning curve. Exploration was zero in every month. The only two model
surprises in the whole run remain the ones first met in month 6
(t17/send_for_esignature) and month 7 (t48/register_vehicle); months 8-95 had
none, and no month needed a plan repair. Each month added about 727 observations
(2,007 after month 1, 70,330 after month 95) while model service stayed flat at
roughly L1 30,500, L1r 1,345, L2 four per month, with 32 drift events (33 in
months 6-7). Months repeat the same 48-workstream ordering problem, so this shows
stable reuse of exact evidence across a growing graph, not generalization to new
work.

Timing. The 95 recorded monthly plans used 300,005 planning seconds (83.3 hours)
and 962 execution seconds (16 minutes). Wall-clock time from the original start
was about 85 hours, including the abandoned first month-4 attempt and the resume
gap; the month-5 projection of 68.2 to 84.1 hours was close, the original
12-hour estimate was not. Planning did not grow with graph size:

| Months | Median plan (s) | Min | Max | Median exec (s) | Observations at end |
|---|---|---|---|---|---|
| 1-10 | 3,454 | 2,720 | 3,953 | 9.1 | 8,550 |
| 11-20 | 2,932 | 2,769 | 3,826 | 8.0 | 15,819 |
| 21-30 | 2,904 | 2,150 | 3,284 | 8.5 | 23,088 |
| 31-40 | 3,411 | 2,484 | 3,893 | 10.2 | 30,354 |
| 41-50 | 3,566 | 2,725 | 4,307 | 11.7 | 37,622 |
| 51-60 | 3,309 | 2,757 | 4,812 | 12.7 | 44,889 |
| 61-70 | 2,834 | 2,688 | 3,082 | 9.5 | 52,158 |
| 71-80 | 2,873 | 2,818 | 2,894 | 8.6 | 59,426 |
| 81-90 | 2,900 | 2,797 | 3,489 | 8.9 | 66,695 |
| 91-95 | 3,329 | 3,297 | 3,445 | 10.9 | 70,330 |

Planning time does not trend with month number or graph size. Host load from
other work on the machine was not recorded, so the spread (2,150 to 4,812 s) is
unexplained.
Per-month rows are in `C:\Users\reese\gats-program\report.json`
(`month_reports`). No source, configuration, budgets or program output were
changed after launch.
