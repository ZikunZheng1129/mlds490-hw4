"""Check BO against exact optima, an equal-budget random control, and a flat surface."""

import argparse
import json
from pathlib import Path

import numpy as np

from bayesian import ACTIVATIONS, LOW, HIGH, run_bo


def surface(batch, activation, best_batch, best_activation):
    # Every activation has its own preferred batch. Only one has peak height 0.96.
    offset = (ACTIVATIONS.index(activation) - ACTIVATIONS.index(best_activation)) % 3
    center = (best_batch, 48, 512)[offset]
    return float(0.96 - 0.055 * offset - 0.18 * abs(np.log2(batch / center)) / 6)


def random_control(evaluate, initial, budget, seed):
    # Reuse the six BO observations; use random proposals for the remaining budget.
    rng = np.random.default_rng(seed)
    seen = {(row["batch"], row["activation"]) for row in initial}
    scores = [row["fitness"] for row in initial]
    while len(scores) < budget:
        batch = int(round(2 ** rng.uniform(np.log2(LOW), np.log2(HIGH))))
        activation = str(rng.choice(ACTIVATIONS))
        if (batch, activation) not in seen:
            seen.add((batch, activation))
            scores.append(evaluate(batch, activation))
    return max(scores)


def validate(budget=18, n_seeds=12):
    records = []
    for best_batch, best_activation in [(LOW, "relu"), (143, "sigmoid"), (HIGH, "tanh")]:
        def evaluate(batch, activation):
            return surface(batch, activation, best_batch, best_activation)

        exact = max(evaluate(b, a) for b in range(LOW, HIGH + 1) for a in ACTIVATIONS)
        bo_gaps, random_gaps = [], []
        exact_hits, correct_activation, unique_trials = 0, 0, []
        for seed in range(n_seeds):
            result = run_bo(evaluate, seed=seed, budget=budget)
            rows = result["progress"]
            best = result["winner"]
            random_best = random_control(evaluate, rows[:result["initial_points"]], budget, seed + 1000)
            bo_gaps.append(exact - best["fitness"])
            random_gaps.append(exact - random_best)
            exact_hits += best["batch"] == best_batch and best["activation"] == best_activation
            correct_activation += best["activation"] == best_activation
            unique_trials.append(len({(r["batch"], r["activation"]) for r in rows}))
        records.append({
            "true_batch": best_batch, "true_activation": best_activation, "true_peak": exact,
            "exact_hits": exact_hits, "correct_activation": correct_activation,
            "min_unique_trials": min(unique_trials),
            "bo_mean_regret": float(np.mean(bo_gaps)),
            "random_mean_regret": float(np.mean(random_gaps)),
            "bo_median_regret": float(np.median(bo_gaps)),
            "bo_wins": int(np.sum(np.array(bo_gaps) < random_gaps)),
            "ties": int(np.sum(np.array(bo_gaps) == random_gaps)),
        })

    flat = run_bo(lambda batch, activation: 0.5, budget=budget)["progress"]
    n_unique = len({(r["batch"], r["activation"]) for r in flat})
    observed_range = max(r["fitness"] for r in flat) - min(r["fitness"] for r in flat)
    assert observed_range == 0 and n_unique == budget
    assert all(r["min_unique_trials"] == budget for r in records)
    assert all(r["correct_activation"] == n_seeds and r["bo_median_regret"] < 0.01 for r in records)
    return {
        "budget": budget, "initial_points": 6, "seeds": list(range(n_seeds)),
        "landscapes": records, "flat_unique_trials": n_unique, "flat_score_range": observed_range,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path to a JSON copy.")
    args = parser.parse_args()
    report = json.dumps(validate(), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
    print(report)
