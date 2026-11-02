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
the original three month summaries. A full optimized month and final completion
remain pending. No follow-up changes have been pushed.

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

## Limits

Synthetic systems, simulated approvals, deterministic drift. The 95 months are
structurally identical, so the monthly plan is the same ordering problem each
time; the compute is real MCTS at width and depth 97, not a new problem each
month. The machine must stay awake for the run.
