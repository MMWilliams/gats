# GATS project guidance

Read `.claude/HANDOFF.md` first when present and resume its exact next step.
It describes the one task in flight, not a historical log. When that task is
finished, remove the handoff; keep lasting research work in `.claude/TODO.md`.
Before clearing a long session, overwrite the handoff with the goal, changed
files, decisions, failed approaches, exact next step, and test commands/results.

## Research and implementation

- Repository: `C:/Users/reese/gats_clean/gats2`, remote
  `https://github.com/MMWilliams/gats`. Python 3.13 is the validated local runtime;
  use `py -3.13` on this machine.
- `gats_mcts/` contains the active MCTS planner, layered world model and SQLite
  transition graph. `integrations/core.py` embeds it in the audited execution loop.
  MCTS replaced the earlier standalone UCB1 selection. UCT within MCTS is still
  a tree-selection policy; do not remove it merely because it uses an upper bound.
- Model layers are L1 published contracts, L1r evidence-based repaired contracts,
  and L2 empirical predictions. These are distinct from the program's two planning
  levels (monthly abstract plans and individual workstream episodes).
- Keep real execution observations distinct from simulated predictions. Preserve
  contradicted observations; revoke an invalid declared footprint instead of
  discarding sensor evidence. Repaired contracts require the existing support
  and context guards. Synchronize shared evidence through the model's graph API.
- Audit source hashes, unique event IDs, state replay, precondition checks and
  human gates are part of the runtime contract. Current corporate runs use
  deterministic sandbox systems and simulated approval, not real business actions.
- Preserve frozen `experiments/` and historical paper artifacts. New development
  results do not retroactively change the v2.2 manuscript. The latest located
  manuscript is `C:/Users/reese/gats-submissions/jair/gats_v2_2_2026_09_17.pdf`.
- The 50-task corporate panel includes two intentionally unreachable tasks.
  The monthly program uses the other 48. Consult `integrations/CORPORATE_RESULTS.md`
  for the two-agent transfer experiment. Repeated known workflows do not establish
  unseen-schema generalization or perfect L1/L2 performance.

## Verification

Use the verify-engineering skill and record acceptance criteria before changes.
Do not skip or weaken failed assertions to obtain a green result.

```powershell
py -3.13 -m pytest tests -q -rN --tb=no
py -3.13 -m integrations.run_deep
```

Seven historical `tests/test_paper_claims.py` failures remain visible at the current
baseline. Separate those failures from the passing active runtime checks; the
overall repository gate is still failed. Reconcile historical interfaces and
claims explicitly rather than editing frozen sources or changing test discovery.
The verification records are in `gats_mcts/VERIFICATION.md` and
`gats_mcts/FOLLOWUP-VERIFICATION.md`.

## Long-running program

The current output is `C:/Users/reese/gats-program`; `run.cmd` launches its
checkpointed 95-month, two-case program. Read `integrations/PROGRAM_RUN.md` and
the current handoff before operating it. The original approximately 12-hour
estimate was invalid because calibration used a two-month catalog. Use actual
95-month-catalog timings and state any remaining-time estimate conditionally.
Do not silently reduce the requested program or search budgets to fit that estimate.

Check `status.json` and its actual process before restarting. A planning search
can take time; timestamp age alone does not establish process death. Never launch
a second writer or change live runtime code while the sole writer is running.
After a crash, back up SQLite through its backup API and preserve the journals,
plans and snapshots, then validate resume on a separate copy before relaunching.
Keep immutable backups. Do not truncate torn journals or discard corrupt evidence.
Scheduler creation was unavailable in the original session; do not assume a
scheduled task exists. Use hidden windows for detached helpers.

```powershell
py -3.13 -m integrations.check_program --output C:/Users/reese/gats-program --months 95 --cases 2 --json results/program-progress.json
py -3.13 -m integrations.check_program --output C:/Users/reese/gats-program --months 95 --cases 2 --require-complete --json results/program-completion.json
```

The first command validates progress. The second returns 2 while valid but
incomplete, 1 for invalid evidence, and 0 only for verified completion. It checks
all 9,120 unique successful cells, 95 closed months, 9,215 abstract executions,
audit replay and corresponding graph evidence. Inspection does not resume the
writer. Old receipts lack some metrics: retain unknown values instead of inventing
zeros. Record the full learning curve before committing/pushing a final result.

The separate read-only monitor uses `C:/Users/reese/gats-program-monitor` for
its own lock, status and inspection artifacts. Its completion artifact must come
from the acceptance checker, never just the writer's status label. The writer
can finalize status before the final report is durable. Monitor interruption or
failure does not authorize stopping or restarting the simulation. Check its
status and actual process before launching another monitor; keep all monitor
outputs outside the simulation directory and source database paths.
