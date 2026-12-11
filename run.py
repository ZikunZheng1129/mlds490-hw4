"""Tune on the development split, freeze both winners, then refit and test."""

import argparse
import json
from pathlib import Path

import numpy as np

from bayesian import run_bo
from genetic import run_ga
from model import (SEED, evaluate, load_test, load_training, refit_model,
                   split_training, tune_model)


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", default=Path("results"), type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    x, y = load_training(args.data)
    train_x, train_y, val_x, val_y = split_training(x, y)
    trials = {}

    def objective(batch, activation):
        pair = (int(batch), str(activation))
        if pair not in trials:
            record = tune_model(train_x, train_y, val_x, val_y, *pair)
            record.update(batch=pair[0], activation=pair[1])
            trials[pair] = record
            save(args.output / "trials.json", list(trials.values()))
            print(f"{len(trials):2d}. {pair[0]:4d} {pair[1]:7s} "
                  f"F1={record['score']:.4f} at epoch {record['best_epoch']} "
                  f"({record['stop_reason']}, {record['stop_epoch']} epochs)", flush=True)
        return trials[pair]["score"]

    ga = run_ga(objective, seed=SEED, population_size=8, generations=8,
                offspring_count=4, mutation_rate=0.30)
    save(args.output / "ga.json", ga)
    budget = ga["unique_evaluations"]
    bo = run_bo(objective, seed=SEED, budget=budget, initial_points=min(6, budget))
    save(args.output / "bo.json", bo)
    winners = {"ga": ga["winner"], "bo": bo["winner"]}
    for winner in winners.values():
        winner["epochs"] = trials[(winner["batch"], winner["activation"])]["best_epoch"]
    save(args.output / "selection.json", winners)
    # Each method's configuration and training length are fixed before opening test.
    test_x, test_y = load_test(args.data)
    output = {}
    for method, winner in winners.items():
        weights, train_f1 = refit_model(x, y, winner["batch"], winner["activation"],
                                        winner["epochs"])
        output[method] = dict(train_f1=train_f1,
                              test=evaluate(weights, test_x, test_y, winner["activation"]))
    counts = {split: np.bincount(labels, minlength=10).tolist() for split, labels in
              [("train", train_y), ("validation", val_y), ("test", test_y)]}
    provenance = args.data / "source.json"
    source = json.loads(provenance.read_text()) if provenance.is_file() else {}
    save(args.output / "final.json", {"data_source": source, "counts": counts, "methods": output})
    print("Selections and final test macro-F1", flush=True)
    for method, result in output.items():
        print(method, winners[method], result["test"]["macro_f1"], flush=True)


if __name__ == "__main__":
    main()
