"""h-add values checked against a separate fixed-point cost reference."""
import itertools
import math
import random

from gats_mcts.heuristic import AdditiveHeuristic


def fixed_point(operators, state, goal):
    costs = {fact: 0 for fact in state}
    while True:
        previous = dict(costs)
        for pre, add, action_cost in operators:
            if pre <= previous.keys():
                candidate = action_cost + sum(previous[f] for f in pre)
                for fact in add:
                    costs[fact] = min(costs.get(fact, math.inf), candidate)
        if costs == previous:
            return sum(costs.get(f, math.inf) for f in goal)


def test_goal_discovery_is_not_goal_settlement():
    operators = [(frozenset(), frozenset({'goal'}), 100),
                 (frozenset(), frozenset({'mid'}), 2),
                 (frozenset({'mid'}), frozenset({'goal'}), 3)]
    h = AdditiveHeuristic(operators, frozenset({'goal'}))
    assert h(frozenset()) == 5
    assert h(frozenset({'goal'})) == 0


def test_all_goal_costs_are_settled_before_stopping():
    operators = [(frozenset(), frozenset({'a'}), 1),
                 (frozenset({'a'}), frozenset({'b'}), 9)]
    assert AdditiveHeuristic(operators, frozenset({'a', 'b'}))(frozenset()) == 11
    assert AdditiveHeuristic(operators, frozenset({'missing'}))(frozenset()) == math.inf


def test_generated_domains_match_fixed_point_for_all_states():
    vocabulary = tuple('abcde')
    for seed in range(20):
        rng = random.Random(seed)
        operators = [(frozenset(rng.sample(vocabulary, rng.randrange(4))),
                      frozenset(rng.sample(vocabulary, rng.randrange(1, 4))), rng.randrange(1, 8))
                     for _ in range(12)]
        goal = frozenset(rng.sample(vocabulary, 2))
        h = AdditiveHeuristic(operators, goal)
        for bits in itertools.product((False, True), repeat=len(vocabulary)):
            state = frozenset(f for f, included in zip(vocabulary, bits) if included)
            assert h(state) == fixed_point(operators, state, goal), (seed, state)


def test_propagation_stops_before_future_months(monkeypatch):
    from gats_mcts import heuristic
    operators = [(frozenset({f'month:{i}'}), frozenset({f'month:{i+1}'}), 1)
                 for i in range(1, 96)]
    popped = []
    original = heuristic.heapq.heappop

    def counted(queue):
        item = original(queue)
        popped.append(item[1])
        return item

    monkeypatch.setattr(heuristic.heapq, 'heappop', counted)
    assert AdditiveHeuristic(operators, frozenset({'month:2'}))(frozenset({'month:1'})) == 1
    assert popped == ['month:1', 'month:2']
