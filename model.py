"""One-hidden-layer digit classifier with mini-batch SGD and validation early stopping."""

import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

CLASSES = 10
HIDDEN = 32
LEARNING_RATE = 0.25
PATIENCE = 36
MIN_GAIN = 0.002
MAX_EPOCHS = 900
SEED = 490


def _pixels(images):
    """Scale intensity and average each 2-by-2 block, retaining the 14-by-14 grid."""
    pixels = np.asarray(images, dtype=np.float32).reshape(-1, 28, 28)
    if pixels.min() < 0 or pixels.max() > 255 or not np.isfinite(pixels).all():
        raise ValueError("Expected finite grayscale values in [0,1] or [0,255].")
    if pixels.max() > 1:
        pixels = pixels / 255.0
    # Express intensity as distance from the image's background (median corner).
    corners = pixels[:, (0, 0, 27, 27), (0, 27, 0, 27)]
    background = np.median(corners, axis=1)
    ink = np.abs(pixels - background[:, None, None])
    pooled = ink.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
    return np.ascontiguousarray(pooled.reshape(-1, 196))


def _digit_arrays(images, labels):
    y = np.asarray(labels).reshape(-1)
    if y.dtype.kind not in "iuf" or not np.isin(y, np.arange(CLASSES)).all():
        raise ValueError("The four HW4 arrays must contain digit IDs 0 through 9.")
    x = _pixels(images)
    if len(x) != len(y):
        raise ValueError("Image count differs from the label count.")
    return x, y.astype(np.int64)


def _load(path, split):
    """Open only the requested partition. Accept extracted arrays or a zip file."""
    path = Path(path)
    image_name, label_name = f"{split}_X.npy", f"{split}_y.npy"
    if path.is_dir():
        return _digit_arrays(np.load(path / image_name), np.load(path / label_name))
    with zipfile.ZipFile(path) as archive:
        names = {Path(member).name: member for member in archive.namelist()
                 if not member.startswith("__MACOSX/")}
        if image_name not in names or label_name not in names:
            raise ValueError(f"Expected {image_name} and {label_name} in {path.name}.")
        with archive.open(names[image_name]) as x, archive.open(names[label_name]) as y:
            return _digit_arrays(np.load(x), np.load(y))


def load_training(path):
    return _load(path, "train")


def load_test(path):
    return _load(path, "test")


def split_training(x, y, seed=SEED):
    """Return a reproducible, stratified 80:20 split of the supplied training file."""
    train, val = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y,
                                  random_state=seed)
    return x[train], y[train], x[val], y[val]


def _initialize(inputs, seed):
    rng = np.random.default_rng(seed)

    def glorot(n_in, n_out):
        scale = (6 / (n_in + n_out)) ** 0.5
        return rng.uniform(-scale, scale, (n_in, n_out)).astype(np.float32)

    return (glorot(inputs, HIDDEN), np.zeros(HIDDEN, np.float32),
            glorot(HIDDEN, CLASSES), np.zeros(CLASSES, np.float32))


def _forward(weights, x, activation):
    w1, b1, w2, b2 = weights
    h = x @ w1 + b1
    if activation == "relu":
        np.maximum(h, 0, out=h)
    elif activation == "tanh":
        np.tanh(h, out=h)
    elif activation == "sigmoid":
        h = 1 / (1 + np.exp(-np.clip(h, -40, 40)))
    else:
        raise ValueError(f"Unknown activation {activation!r}")
    return h, h @ w2 + b2


def _epoch(weights, x, y, batch, activation, rng):
    w1, b1, w2, b2 = weights
    order = rng.permutation(len(y))
    for start in range(0, len(order), batch):
        indices = order[start:start + batch]
        features, labels = x[indices], y[indices]
        h, logits = _forward(weights, features, activation)
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities[np.arange(len(labels)), labels] -= 1
        probabilities /= len(labels)
        dh = probabilities @ w2.T
        if activation == "relu":
            dh *= h > 0
        elif activation == "tanh":
            dh *= 1 - h * h
        else:
            dh *= h * (1 - h)
        w2 -= LEARNING_RATE * (h.T @ probabilities)
        b2 -= LEARNING_RATE * probabilities.sum(axis=0)
        w1 -= LEARNING_RATE * (features.T @ dh)
        b1 -= LEARNING_RATE * dh.sum(axis=0)


def score_predictions(y, predicted):
    """Macro-F1 across all ten digit IDs; undefined class F1 is zero."""
    confusion = np.bincount(CLASSES * y + predicted, minlength=CLASSES ** 2)
    confusion = confusion.reshape(CLASSES, CLASSES)
    denom = confusion.sum(axis=0) + confusion.sum(axis=1)
    per_class = np.divide(2 * np.diag(confusion), denom, where=denom > 0,
                          out=np.zeros(CLASSES))
    return {"macro_f1": float(per_class.mean()), "per_class_f1": per_class.tolist(),
            "confusion": confusion.tolist()}


def evaluate(weights, x, y, activation):
    predicted = _forward(weights, x, activation)[1].argmax(axis=1)
    return score_predictions(y, predicted)


def tune_model(x_train, y_train, x_val, y_val, batch, activation, seed=SEED,
               patience=PATIENCE, max_epochs=MAX_EPOCHS):
    """Train to a plateau and return the score and epoch of its best checkpoint."""
    weights = _initialize(x_train.shape[1], seed)
    shuffle = np.random.default_rng(seed + 1)
    history = []
    anchor, last_gain = -np.inf, 0
    for epoch in range(1, max_epochs + 1):
        _epoch(weights, x_train, y_train, batch, activation, shuffle)
        score = evaluate(weights, x_val, y_val, activation)["macro_f1"]
        history.append(score)
        if score >= anchor + MIN_GAIN:
            anchor, last_gain = score, epoch
        if epoch - last_gain >= patience:
            break
    best = int(np.argmax(history))
    return {"score": history[best], "best_epoch": best + 1, "stop_epoch": len(history),
            "stop_reason": "plateau" if epoch - last_gain >= patience else "epoch_cap",
            "val_f1": history}


def refit_model(x, y, batch, activation, epochs, seed=SEED):
    """Retrain from the fixed initialization for the selected number of epochs."""
    weights = _initialize(x.shape[1], seed)
    shuffle = np.random.default_rng(seed + 1)
    history = []
    for _ in range(epochs):
        _epoch(weights, x, y, batch, activation, shuffle)
        history.append(evaluate(weights, x, y, activation)["macro_f1"])
    return weights, history
