"""Compare complete GA, BO and random searches on the real validation split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
import json
from pathlib import Path

import numpy as np

from bayesian import run_bo
from genetic import ACTIVATIONS, MAX_BATCH, MIN_BATCH, run_ga
from model import SEED, load_training, split_training, tune_model

BUDGET = 18
SEARCH_SEEDS = range(8)
INITIAL_POINTS = 6


def run_seed(seed, data):
    split = split_training(*load_training(data), seed=SEED)

    @cache
    def score(batch, activation):
        return tune_model(*split, batch, activation, seed=SEED)["score"]

    def record(batch, activation):
        return {"batch": batch, "activation": activation, "fitness": score(batch, activation)}

    ga_trials = []

    def ga_objective(batch, activation):
        row = record(batch, activation)
        ga_trials.append(row)
        return row["fitness"]

    ga = run_ga(ga_objective, seed=seed, population_size=8, offspring_count=4,
                generations=200, mutation_rate=0.30, evaluation_budget=BUDGET)
    bo = run_bo(score, seed=seed, budget=BUDGET, initial_points=INITIAL_POINTS)
    bo_trials = [{key: row[key] for key in ("batch", "activation", "fitness")}
                 for row in bo["progress"]]

    # Share only the random initial design with BO, then draw independent proposals.
    random_trials = bo_trials[:INITIAL_POINTS].copy()
    seen = {(row["batch"], row["activation"]) for row in random_trials}
    rng = np.random.default_rng([seed, 704])
    while len(random_trials) < BUDGET:
        batch = round(2 ** rng.uniform(np.log2(MIN_BATCH), np.log2(MAX_BATCH)))
        activation = str(rng.choice(ACTIVATIONS))
        if (batch, activation) not in seen:
            seen.add((batch, activation))
            random_trials.append(record(batch, activation))

    methods = {"ga": {"trials": ga_trials, "winner": ga["winner"]},
               "bo": {"trials": bo_trials, "winner": bo["winner"]},
               "random": {"trials": random_trials,
                          "winner": max(random_trials, key=lambda row: row["fitness"])}}
    for result in methods.values():
        trials = result["trials"]
        pairs = {(r["batch"], r["activation"]) for r in trials}
        if len(trials) != BUDGET or len(pairs) != BUDGET or result["winner"] not in trials:
            raise ValueError(f"Unexpected budget or winner for search seed {seed}.")
    print(f"Seed {seed}: " + ", ".join(f"{k} {r['winner']['fitness']:.4f}"
                                      for k, r in methods.items()), flush=True)
    return {"seed": seed, "methods": methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/search_validation.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(partial(run_seed, data=args.data), SEARCH_SEEDS))
    result = {"budget": BUDGET, "bo_random_shared_start": INITIAL_POINTS,
              "training_seed": SEED, "split_seed": SEED, "runs": runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
