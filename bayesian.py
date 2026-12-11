"""Gaussian-process Bayesian optimization of an integer batch and an activation."""

import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.acquisition import UpperConfidenceBound
from sklearn.gaussian_process.kernels import Matern


ACTIVATIONS = ("relu", "sigmoid", "tanh")
LOW, HIGH = 16, 1024


def encode(batch, activation):
    # All four GP coordinates have unit range. Category distances are identical.
    return {
        "log_batch": float(np.log2(batch / LOW) / np.log2(HIGH / LOW)),
        **{name: float(activation == name) for name in ACTIVATIONS},
    }


def decode(parameters):
    batch = int(round(LOW * (HIGH / LOW) ** parameters["log_batch"]))
    return batch, max(ACTIVATIONS, key=parameters.get)


class GridUCB(UpperConfidenceBound):
    """Maximize the package's UCB on every legal, as-yet-unmeasured pair."""

    def __init__(self, kappa):
        super().__init__(kappa=kappa)
        self.grid = None
        self.prediction = {}

    def suggest(self, gp, target_space, **kwargs):
        if self.grid is None:
            self.grid = np.array([
                target_space.params_to_array(encode(batch, activation))
                for batch in range(LOW, HIGH + 1) for activation in ACTIVATIONS
            ])
        candidates = self.grid[[point not in target_space for point in self.grid]]
        gp.fit(target_space.params, target_space.target)
        mean, sd = gp.predict(candidates, return_std=True)
        index = int(np.argmax(self.base_acq(mean, sd)))
        self.prediction = {"predicted_mean": float(mean[index]), "predicted_sd": float(sd[index])}
        return candidates[index]


def run_bo(evaluate, seed=490, budget=18, initial_points=6):
    """Call evaluate(batch, activation) once per trial and return a chronological log."""
    if not 1 <= initial_points <= budget <= (HIGH - LOW + 1) * len(ACTIVATIONS):
        raise ValueError("Require 1 <= initial_points <= budget <= 3027.")
    rng = np.random.default_rng(seed)
    # Cover the log-batch range and balance the three activations at initialization.
    levels = (rng.permutation(initial_points) + rng.random(initial_points)) / initial_points
    initial_batches = np.rint(LOW * (HIGH / LOW) ** levels).astype(int)
    initial_activations = rng.permutation(np.resize(ACTIVATIONS, initial_points))
    warmup = list(zip(initial_batches, initial_activations))

    acquisition = GridUCB(kappa=2.0)
    bounds = {key: (0.0, 1.0) for key in encode(LOW, "relu")}
    optimizer = BayesianOptimization(f=None, pbounds=bounds, acquisition_function=acquisition,
                                     random_state=seed, verbose=0)
    optimizer.set_gp_params(kernel=Matern(length_scale=0.4, length_scale_bounds="fixed", nu=2.5),
                            alpha=1e-6, normalize_y=True)
    progress = []
    best = -np.inf
    for trial in range(1, budget + 1):
        if trial <= initial_points:
            batch, activation = warmup[trial - 1]
            batch, activation = int(batch), str(activation)
            parameters = encode(batch, activation)
            # Rounding can collide when the requested warm-up contains many strata.
            while optimizer.space.params_to_array(parameters) in optimizer.space:
                batch = int(rng.integers(LOW, HIGH + 1))
                activation = str(rng.choice(ACTIVATIONS))
                parameters = encode(batch, activation)
            phase, prediction = "initial", {"predicted_mean": None, "predicted_sd": None}
        else:
            parameters = optimizer.suggest()
            batch, activation = decode(parameters)
            phase, prediction = "UCB", acquisition.prediction
        target = float(evaluate(batch, activation))
        if not np.isfinite(target):
            raise ValueError("The black-box validation score must be finite.")
        optimizer.register(params=parameters, target=target)
        best = max(best, target)
        progress.append({"trial": trial, "phase": phase, "batch": batch, "activation": activation,
                         "fitness": target, "best_so_far": best, **prediction})
    winner = max(progress, key=lambda row: row["fitness"])
    return {"seed": seed, "budget": budget, "initial_points": initial_points, "kappa": 2.0,
            "progress": progress, "winner": {key: winner[key] for key in ("batch", "activation", "fitness")}}
