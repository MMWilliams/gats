"""Compare unchanged MCTS decisions using the old and optimized h-add code."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import types

from gats_mcts import MCTSPlanner, TransitionGraph
import gats_mcts.search as search
from .core import AuditedRuntime
from .run_program import ProgramSystem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference-revision', default='7f8eaf1')
    parser.add_argument('--simulations', type=int, default=2)
    parser.add_argument('--depth', type=int, default=104)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    original = subprocess.check_output(['git', 'show', args.reference_revision + ':gats_mcts/heuristic.py'])
    reference = types.ModuleType('reference_heuristic')
    exec(compile(original, '<frozen reference heuristic>', 'exec'), reference.__dict__)
    optimized = search.AdditiveHeuristic
    rows = []
    try:
        # Alternate measurement order; each decision has a fresh graph/model.
        for repeat in range(args.repeats):
            methods = [('reference', reference.AdditiveHeuristic), ('optimized', optimized)]
            if repeat % 2:
                methods.reverse()
            for method, implementation in methods:
                search.AdditiveHeuristic = implementation
                with tempfile.TemporaryDirectory() as directory:
                    graph = TransitionGraph(store_predictions=False)
                    try:
                        system = ProgramSystem(95, 2, graph, directory)
                        runtime = AuditedRuntime(system, {'month:2'}, graph=graph)
                        planner = MCTSPlanner(runtime.world_model, simulations=args.simulations,
                                              max_depth=args.depth, seed=0)
                        started = time.perf_counter()
                        result = planner.search(system.observe(), {'month:2'})
                        row = {'method': method, 'repeat': repeat,
                               'seconds': time.perf_counter()-started, 'result': asdict(result)}
                        rows.append(row)
                        print(f"{method} repeat {repeat}: {row['seconds']:.3f}s, {result.model_requests} queries", flush=True)
                    finally:
                        graph.close()
    finally:
        search.AdditiveHeuristic = optimized
    same = all(row['result'] == rows[0]['result'] for row in rows)
    medians = {method: statistics.median(r['seconds'] for r in rows if r['method'] == method)
               for method in ('reference', 'optimized')}
    result = {'scope': '95-month/two-case first decision, same seed and limits; timings are host-dependent',
              'reference_revision': args.reference_revision,
              'reference_sha256': hashlib.sha256(original).hexdigest(),
              'optimized_sha256': hashlib.sha256(Path('gats_mcts/heuristic.py').read_bytes()).hexdigest(),
              'simulations': args.simulations, 'depth': args.depth, 'rows': rows,
              'identical_search_results': same, 'median_seconds': medians,
              'median_speedup': medians['reference']/medians['optimized']}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))
    return 0 if same else 1


if __name__ == '__main__':
    raise SystemExit(main())
