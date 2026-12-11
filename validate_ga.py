"""Scientific controls for the genetic search. Run: python validate_ga.py"""

import json
import random
from collections import Counter
from statistics import mean

from genetic import ACTIVATIONS, MAX_BATCH, MIN_BATCH, choose_parent, crossover, run_ga


def roulette_control(scores, draws=30000):
    population = [{"id": i, "fitness": score} for i, score in enumerate(scores)]
    rng = random.Random(71)
    counts = Counter(choose_parent(population, rng)["id"] for _ in range(draws))
    shares = [counts[i] / draws for i in range(len(scores))]
    expected = ([score / sum(scores) for score in scores] if sum(scores)
                else [1 / len(scores)] * len(scores))
    assert max(abs(a - b) for a, b in zip(shares, expected)) < 0.015
    return {"draws": draws, "expected": expected, "observed": shares}


def replacement_control():
    # When exactly one activation has positive fitness, every newborn must inherit it.
    outcomes = {}
    for target in ACTIVATIONS:
        run = run_ga(lambda b, a: float(a == target), mutation_rate=0, generations=4)
        means = [row["mean_fitness"] for row in run["generations"]]
        assert means[0] == 1 / 3 and means[-1] == 1
        for previous, current in zip(run["generations"], run["generations"][1:]):
            residents = previous["population"]
            by_age = sorted(residents, key=lambda m: (-m["age"], m["id"]))
            actual_ids = {m["id"] for m in current["population"]}
            retired_ids = {m["id"] for m in residents} - actual_ids
            assert retired_ids == {m["id"] for m in by_age[:2]}
            assert all(m["activation"] == target for m in current["population"] if m["age"] == 0)
        outcomes[target] = means
    low = {"batch": MIN_BATCH, "activation": "relu"}
    high = {"batch": MAX_BATCH, "activation": "tanh"}
    children = crossover(low, high)
    assert children == ((MIN_BATCH, "tanh"), (MAX_BATCH, "relu"))
    return {"mean_fitness_by_generation": outcomes, "boundary_crossover_children": children}


def hidden_peak(batch, activation):
    # A flat signal outside the optimum mimics indistinguishable validation scores.
    return 1.0 if 96 <= batch <= 160 and activation == "relu" else 0.1


def mutation_control(trials=48):
    oracle = max(hidden_peak(b, a) for b in range(MIN_BATCH, MAX_BATCH + 1) for a in ACTIVATIONS)
    outcomes = {}
    seeds = []
    seed = 0
    while len(seeds) < trials:
        initial = run_ga(hidden_peak, seed=seed, generations=1)["generations"][0]["population"]
        if all(not 96 <= m["batch"] <= 160 for m in initial):
            seeds.append(seed)
        seed += 1

    for rate in (0.0, 0.3):
        ever_found, final_found, calls, final_gaps = 0, 0, [], []
        for seed in seeds:
            visited = []

            def counted_score(batch, activation):
                visited.append((batch, activation))
                return hidden_peak(batch, activation)

            run = run_ga(counted_score, seed=seed, generations=30, offspring_count=2,
                         mutation_rate=rate)
            last = run["generations"][-1]["population"]
            final_score = run["winner"]["fitness"]
            assert final_score == max(hidden_peak(m["batch"], m["activation"]) for m in last)
            assert len(visited) == len(set(visited)) == run["unique_evaluations"]
            ever_found += any(hidden_peak(*pair) == oracle for pair in visited)
            final_found += final_score == oracle
            final_gaps.append(oracle - final_score)
            calls.append(len(visited))
        outcomes[str(rate)] = {"ever_found": ever_found, "final_found": final_found,
                               "mean_final_gap": mean(final_gaps), "mean_fits": mean(calls)}
    assert outcomes["0.0"]["ever_found"] == 0
    assert outcomes["0.3"]["final_found"] > 0
    return {"paired_seeds": trials, "generations": 30, "oracle": oracle,
            "mutation_rate": outcomes}


def validate():
    return {"weighted_roulette": roulette_control([0.1, 0.2, 0.7]),
            "zero_roulette": roulette_control([0, 0, 0]),
            "activation_reversal": replacement_control(),
            "hidden_optimum": mutation_control()}


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
