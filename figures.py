"""Vector plots for reportlab. Figure bounds include axes, labels and legends."""

import math
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth


BLUE, ORANGE = "#194D70", "#B04D22"
INK, GRID, BAND = "#20252A", "#D2DADF", "#D4E3EC"
FONT, SIZE = "Helvetica", 12


def dot(c, x, y, color, shape, radius=3):
    c.setFillColor(HexColor(color))
    if shape == "circle":
        c.circle(x, y, radius, stroke=0, fill=1)
    elif shape == "square":
        c.rect(x - radius, y - radius, 2 * radius, 2 * radius, stroke=0, fill=1)
    else:
        p = c.beginPath()
        p.moveTo(x, y + radius + 0.6)
        p.lineTo(x + radius + 0.6, y)
        p.lineTo(x, y - radius - 0.6)
        p.lineTo(x - radius - 0.6, y)
        p.close()
        c.drawPath(p, stroke=0, fill=1)


def line(c, points, color, width=1.6, dashed=False):
    if len(points) < 2:
        return
    c.saveState()
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    if dashed:
        c.setDash(5, 3)
    path = c.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    c.drawPath(path)
    c.restoreState()


def y_ticks(values, bounded):
    lo, hi = min(values), max(values)
    if hi == lo:
        lo, hi = lo - 0.01, hi + 0.01
    raw = (hi - lo) / 3
    order = 10 ** math.floor(math.log10(raw))
    step = min((factor * order for factor in (1, 2, 2.5, 5, 10)),
               key=lambda size: abs(math.log(size / raw)))
    first, last = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    values = [round(i * step, 9) for i in range(first, last + 1)]
    if bounded:
        values = sorted({min(1.0, max(0.0, value)) for value in values})
    decimals = next(k for k in range(10) if abs(round(step, k) - step) < 1e-9)
    return values, decimals


def axes(c, x, y, w, h, start, finish, values, ylabel, xlabel, legend, bounded=True):
    """Draw a compact frame and return data-to-page coordinate transforms."""
    c.setFont(FONT, SIZE)
    c.setFillColor(HexColor(INK))
    c.drawString(x, y + h - 12, ylabel)
    right = x + w
    for label, color, shape in reversed(legend):
        text_width = stringWidth(label, FONT, SIZE)
        right -= text_width
        c.setFillColor(HexColor(INK))
        c.drawString(right, y + h - 12, label)
        if shape == "band":
            c.setFillColor(HexColor(color))
            c.rect(right - 20, y + h - 11, 15, 7, stroke=0, fill=1)
        else:
            dot(c, right - 10, y + h - 8, color, shape)
        right -= 32

    ticks, decimals = y_ticks(values, bounded)
    left, right = x + 42, x + w - 14
    bottom, top = y + 37, y + h - 29
    # Small visual padding keeps symbols at an extreme inside the frame.
    def xp(value):
        return left + 5 + (value - start) / max(1, finish - start) * (right - left - 10)

    def yp(value):
        return bottom + 4 + (value - ticks[0]) / (ticks[-1] - ticks[0]) * (top - bottom - 8)

    for tick in ticks:
        pos = yp(tick)
        line(c, [(left, pos), (right, pos)], GRID, 0.55)
        c.setFillColor(HexColor(INK))
        c.drawRightString(left - 5, pos - 4, f"{tick:.{decimals}f}")
    line(c, [(left, top), (left, bottom), (right, bottom)], INK, 0.7)
    n = min(9, finish - start + 1)
    for i in range(n):
        tick = round(start + (finish - start) * i / max(1, n - 1))
        pos = xp(tick)
        line(c, [(pos, bottom), (pos, bottom - 3)], INK, 0.7)
        c.setFillColor(HexColor(INK))
        c.drawCentredString(pos, bottom - 15, str(tick))
    c.drawCentredString((left + right) / 2, y + 3, xlabel)
    return xp, yp


def ga_plot(c, ga, x, y, w, h):
    rows = ga["generations"]
    c.saveState()
    legend = [("Population mean", BLUE, "circle"), ("Best", ORANGE, "diamond")]
    values = [r[k] for r in rows for k in ("mean_fitness", "best_fitness")]
    xp, yp = axes(c, x, y, w, h, 1, len(rows), values, "Validation macro-F1",
                  "Generation", legend)
    for key, (_, color, shape) in zip(("mean_fitness", "best_fitness"), legend):
        points = [(xp(row["generation"]), yp(row[key])) for row in rows]
        line(c, points, color, dashed=key == "best_fitness")
        for px, py in points:
            dot(c, px, py, color, shape)
    c.restoreState()


def turnover_plot(c, ga, x, y, w, h):
    pairs = []
    for before, after in zip(ga["generations"], ga["generations"][1:]):
        remaining = {m["id"] for m in after["population"]}
        retired = [m["fitness"] for m in before["population"] if m["id"] not in remaining]
        newborn = [m["fitness"] for m in after["population"] if m["age"] == 0]
        pairs.append((after["generation"], mean(retired), mean(newborn)))
    c.saveState()
    legend = [("Retired", BLUE, "circle"), ("Newborn", ORANGE, "diamond")]
    values = [v for _, a, b in pairs for v in (a, b)]
    xp, yp = axes(c, x, y, w, h, pairs[0][0], pairs[-1][0], values,
                  "Mean validation macro-F1", "Incoming generation", legend)
    for generation, retired, newborn in pairs:
        a, b = (xp(generation) - 3, yp(retired)), (xp(generation) + 3, yp(newborn))
        line(c, [a, b], INK, 1)
        dot(c, *a, BLUE, "circle")
        dot(c, *b, ORANGE, "diamond")
    c.restoreState()


def learning_plot(c, final, x, y, w, h):
    curves = [final["methods"][name]["train_f1"] for name in ("ga", "bo")]
    c.saveState()
    legend = [("GA", BLUE, "circle"), ("BO", ORANGE, "diamond")]
    xp, yp = axes(c, x, y, w, h, 1, max(map(len, curves)), curves[0] + curves[1],
                  "Training macro-F1", "Refit epoch", legend)
    for i, (values, (_, color, marker)) in enumerate(zip(curves, legend)):
        points = [(xp(epoch), yp(v)) for epoch, v in enumerate(values, 1)]
        line(c, points, color, width=2.2 if i == 0 else 1.5, dashed=i == 1)
        # Sparse markers identify each curve even if the trajectories overlap.
        stride = max(2, len(points) // 8)
        for px, py in points[i::stride]:
            dot(c, px, py, color, marker, 2.4)
        dot(c, *points[-1], color, marker)
    c.restoreState()


def bo_plot(c, bo, x, y, w, h):
    rows = [r for r in bo["progress"] if r["predicted_mean"] is not None]
    trials = [r["trial"] for r in rows]
    error = [100 * (r["fitness"] - r["predicted_mean"]) for r in rows]
    interval = [200 * r["predicted_sd"] for r in rows]
    c.saveState()
    legend = [("Observed error", ORANGE, "diamond"), ("±2 GP SD", BAND, "band")]
    xp, yp = axes(c, x, y, w, h, trials[0], trials[-1], error + interval + [-v for v in interval],
                  "Prediction error (F1 points)", "Bayesian optimization trial", legend, bounded=False)
    upper = [(xp(t), yp(v)) for t, v in zip(trials, interval)]
    lower = [(xp(t), yp(-v)) for t, v in zip(trials, interval)]
    area = c.beginPath()
    area.moveTo(*upper[0])
    for point in upper[1:] + lower[::-1]:
        area.lineTo(*point)
    area.close()
    c.setFillColor(HexColor(BAND))
    c.drawPath(area, stroke=0, fill=1)
    line(c, upper, BLUE, 0.75)
    line(c, lower, BLUE, 0.75)
    line(c, [(xp(trials[0]), yp(0)), (xp(trials[-1]), yp(0))], INK, 0.8, dashed=True)
    for t, v in zip(trials, error):
        dot(c, xp(t), yp(v), ORANGE, "diamond", 2.8)
    c.restoreState()


def search_plot(c, search, x, y, w, h):
    """Mean of the running validation maximum in each independent search."""
    from itertools import accumulate

    legend = [("GA", BLUE, "circle"), ("BO", ORANGE, "diamond"),
              ("Random", "#496454", "square")]
    curves = []
    for label, _, _ in legend:
        histories = []
        for run in search["runs"]:
            trials = run["methods"][label.lower()]["trials"]
            histories.append(list(accumulate((row["fitness"] for row in trials), max)))
        curves.append([mean(column) for column in zip(*histories, strict=True)])

    c.saveState()
    values = [score for curve in curves for score in curve]
    xp, yp = axes(c, x, y, w, h, 1, len(curves[0]), values, "Mean best validation macro-F1",
                  "Distinct configurations evaluated", legend)
    for i, (curve, (_, color, marker)) in enumerate(zip(curves, legend)):
        points = [(xp(trial), yp(score)) for trial, score in enumerate(curve, 1)]
        line(c, points, color, width=1.5, dashed=i == 1)
        for px, py in points[i::3]:
            dot(c, px, py, color, marker, 2.6)
    c.restoreState()
