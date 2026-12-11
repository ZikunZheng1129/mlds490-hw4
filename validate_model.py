"""Run controlled experiments on the tuning split, without loading the test set."""
import argparse
import json
from pathlib import Path

import numpy as np

from model import evaluate, load_training, refit_model, score_predictions, split_training, tune_model


def label_control(split):
    """Break the training association, preserving class counts and SGD randomness."""
    x_train, y_train, x_val, y_val = split
    shuffled = np.random.default_rng(772).permutation(y_train)
    output = {}
    for name, labels in (("original", y_train), ("shuffled", shuffled)):
        result = tune_model(x_train, labels, x_val, y_val, 128, "relu", seed=490)
        output[name] = {
            "validation_f1": result["score"],
            "best_epoch": result["best_epoch"],
            "stop_epoch": result["stop_epoch"],
        }
    output["original_minus_shuffled"] = (
        output["original"]["validation_f1"] - output["shuffled"]["validation_f1"]
    )
    output["batch"] = 128
    output["activation"] = "relu"
    return output


def metric_control(y_train, y_val):
    """A constant predictor's only nonzero F1 is computable from prevalence."""
    digit = int(np.bincount(y_train, minlength=10).argmax())
    prevalence = float(np.mean(y_val == digit))
    expected = 2 * prevalence / (1 + prevalence) / 10
    observed = score_predictions(y_val, np.full_like(y_val, digit))["macro_f1"]
    if not np.isclose(observed, expected, rtol=0, atol=1e-12):
        raise AssertionError("Constant-predictor macro-F1 disagrees with the analytic value")
    return {
        "constant_digit": digit,
        "accuracy": prevalence,
        "expected_macro_f1": expected,
        "observed_macro_f1": observed,
    }


def seed_control(split, winners):
    """Hold the split and winners fixed and pair each run's SGD randomness."""
    rows = []
    for seed in (1490, 2490):
        fitted = {}
        row = {"seed": seed}
        for method in ("ga", "bo"):
            batch = winners[method]["batch"]
            activation = winners[method]["activation"]
            key = (batch, activation)
            if key not in fitted:
                fitted[key] = tune_model(*split, batch, activation, seed=seed)
            result = fitted[key]
            row[method] = {
                "batch": batch,
                "activation": activation,
                "validation_f1": result["score"],
                "best_epoch": result["best_epoch"],
                "stop_epoch": result["stop_epoch"],
            }
        row["bo_minus_ga"] = row["bo"]["validation_f1"] - row["ga"]["validation_f1"]
        rows.append(row)
    return rows


def duplicate_control(split, winners):
    """Recreate the winning checkpoints and score only unseen validation inputs."""
    x_train, y_train, x_val, y_val = split
    train_keys = {row.tobytes() for row in x_train}
    unseen = np.array([row.tobytes() not in train_keys for row in x_val])
    results = {"overlap_rows": int((~unseen).sum()), "unseen_rows": int(unseen.sum())}
    for method in ("ga", "bo"):
        winner = winners[method]
        activation = winner["activation"]
        weights, _ = refit_model(x_train, y_train, winner["batch"], activation, winner["epochs"])
        full = evaluate(weights, x_val, y_val, activation)["macro_f1"]
        results[method] = {
            "all_validation_f1": full,
            "replayed_minus_recorded": full - winner["fitness"],
            "unseen_validation_f1": evaluate(weights, x_val[unseen], y_val[unseen],
                                              activation)["macro_f1"] if unseen.any() else None,
        }
    return results


def patience_control(split):
    """Give an endpoint configuration longer to improve on a slow validation plateau."""
    rows = []
    for batch, activation in ((16, "relu"), (1024, "sigmoid")):
        row = {"batch": batch, "activation": activation}
        for patience in (12, 36):
            result = tune_model(*split, batch, activation, seed=490, patience=patience)
            row[str(patience)] = {
                "validation_f1": result["score"],
                "best_epoch": result["best_epoch"],
                "stop_epoch": result["stop_epoch"],
                "stop_reason": result["stop_reason"],
            }
        row["f1_change"] = row["36"]["validation_f1"] - row["12"]["validation_f1"]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=Path("results/selection.json"),
                        help="Winning configurations saved by run.py")
    parser.add_argument("--output", type=Path, default=Path("results/model_validation.json"))
    args = parser.parse_args()
    winners = json.loads(args.selection.read_text())
    split = split_training(*load_training(args.data), seed=490)
    results = {
        "train_size": len(split[1]),
        "validation_size": len(split[3]),
        "majority_predictor": metric_control(split[1], split[3]),
        "label_control": label_control(split),
        "paired_seed_validation": seed_control(split, winners),
        "duplicate_control": duplicate_control(split, winners),
        "patience_control": patience_control(split),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
