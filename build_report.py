"""Rebuild the submitted PDF from saved results, without training a model."""

import argparse
import json
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from figures import bo_plot, ga_plot, learning_plot, search_plot, turnover_plot

ROOT = Path(__file__).resolve().parent
BLUE = "#194D70"
INK = "#20252A"
GREY = "#51616B"
RULE = "#D2DADF"
X, W = 72, 468
ACT = {"relu": "ReLU", "tanh": "tanh", "sigmoid": "sigmoid"}


class Page:
    def __init__(self, canvas, title, page):
        self.c = canvas
        self.y = 707
        self.text(X, self.y, title, "Helvetica-Bold", BLUE)
        self.c.setFont("Helvetica", 12)
        self.c.setFillColor(colors.HexColor(GREY))
        self.c.drawRightString(X + W, self.y, str(page))
        self.y -= 9
        self.rule()
        self.y -= 13

    def text(self, x, y, s, font="Helvetica", color=INK):
        self.c.setFont(font, 12)
        self.c.setFillColor(colors.HexColor(color))
        self.c.drawString(x, y, s)

    def rule(self):
        self.c.setStrokeColor(colors.HexColor(RULE))
        self.c.setLineWidth(0.6)
        self.c.line(X, self.y, X + W, self.y)

    def p(self, s, gap=8):
        style = ParagraphStyle("body", fontName="Helvetica", fontSize=12, leading=15.5,
                               textColor=colors.HexColor(INK))
        p = Paragraph(s, style)
        _, height = p.wrap(W, 1000)
        self.y -= height
        p.drawOn(self.c, X, self.y)
        self.y -= gap

    def table(self, headers, rows, widths, line_height=20):
        if sum(widths) > W:
            raise ValueError("Table exceeds the text width")
        for i, row in enumerate([headers, *rows]):
            x = X
            for s, w in zip(row, widths):
                font = "Helvetica-Bold" if i == 0 else "Helvetica"
                if self.c.stringWidth(str(s), font, 12) > w - 4:
                    raise ValueError(f"Cell does not fit: {s!r}")
                self.text(x, self.y - 12, str(s), font, BLUE if i == 0 else INK)
                x += w
            self.y -= line_height
            if i == 0:
                self.rule()
        self.y -= 8

    def plot(self, func, data, height):
        self.y -= height
        func(self.c, data, X, self.y, W, height)
        self.y -= 7

    def end(self):
        if self.y + 7 < 72:
            raise ValueError(f"Page {self.c.getPageNumber()} below bottom margin: {self.y}")
        self.c.showPage()


def overview(c, data, url):
    final, selection = data["final"], data["selection"]
    n = {name: sum(counts) for name, counts in final["counts"].items()}
    p = Page(c, "Assignment 4  |  AutoML for handwritten digits", 1)
    owner, repo = url.rstrip("/").split("/")[-2:]
    p.p(f"<b>Zikun Zheng</b> &nbsp; | &nbsp; MLDS 490<br/>"
        f"GitHub username: {escape(owner)} &nbsp; | &nbsp; Repository: {escape(repo)}<br/>"
        f'<a href="{escape(url)}" color="{BLUE}">{escape(url)}</a>', 10)
    p.p(f"<b>Data.</b> I kept FEMNIST digits 0-9. A stratified 80/20 split of train_X.npy "
        f"and train_y.npy gave {n['train']:,} training and {n['validation']:,} validation images "
        f"(seed 490). I used test_X.npy and test_y.npy ({n['test']:,} images) only to score "
        "the final refits.")
    p.p("<b>Model and search.</b> I measured intensity relative to each image's corner background "
        "and averaged 2-by-2 pixel blocks. The network has 196 inputs, 32 hidden units and 10 "
        "softmax outputs. Mini-batch SGD minimizes cross-entropy at learning rate 0.25. The genetic "
        "algorithm (GA) and Bayesian optimization (BO) tuned batch size B (integers 16-1,024) "
        "and activation (ReLU, sigmoid or tanh).")
    trials = data["trials"]
    plateaus = sum(r["stop_reason"] == "plateau" for r in trials)
    p.p(f"<b>Fitness.</b> I averaged F1 equally across all ten digits, assigning zero to an "
        "undefined class score. With split, initialization and epoch shuffles fixed, training "
        "stopped after 36 epochs without a validation gain of at least 0.002 over the last "
        f"qualifying high. {plateaus}/{len(trials)} distinct fits stopped before the 900-epoch cap. "
        "Each search evaluated 18 pairs. The highest validation F1 was the fitness, and its "
        "earliest epoch set the refit length.")
    rows = [[k.upper(), s["batch"], ACT[s["activation"]], s["epochs"],
             f"{s['fitness']:.4f}", f"{final['methods'][k]['test']['macro_f1']:.4f}"]
            for k, s in selection.items()]
    p.table(["Search", "Batch", "Activation", "Refit epochs", "Validation F1", "Test F1"],
            rows, [58, 48, 77, 95, 105, 85], 18)
    p.plot(learning_plot, final, 148)
    p.p("<b>Figure 1.</b> Training macro-F1 after each epoch of refitting on training and "
        "validation images combined. Both methods chose ReLU. "
        f"GA selected B = {selection['ga']['batch']} and BO selected B = {selection['bo']['batch']}.")
    p.p("<b>Trade-offs.</b> GA can combine useful traits from different parents, but age-based "
        "replacement can remove a strong candidate. BO directs each fit toward a promising or "
        "uncertain region. Its choices depend on how well the surrogate predicts unseen scores.")
    p.end()


def genetic_page(c, data):
    ga, tests = data["ga"], data["ga_validation"]
    p = Page(c, "Genetic algorithm", 2)
    p.p("I wrote the GA from scratch. Its eight chromosomes each encoded batch size and "
        "activation. The initial population covered both batch limits and all activations. Roulette selection weighted "
        "parents by validation F1. One-point crossover exchanged activations between parents. "
        "Each child had a 30% chance of resetting one gene. Four children replaced the four "
        "oldest members per generation, with birth order breaking age ties.")
    p.plot(ga_plot, ga, 134)
    h, w = ga["generations"], ga["winner"]
    p.p(f"<b>Figure 2.</b> Mean fitness rose from {h[0]['mean_fitness']:.4f} to "
        f"{h[-1]['mean_fitness']:.4f}. The best member of the last generation "
        f"({h[-1]['generation']}) was B = {w['batch']}, {ACT[w['activation']]} "
        f"(validation F1 {w['fitness']:.4f}).")
    p.plot(turnover_plot, ga, 134)
    improvements = sum(b["mean_fitness"] > a["mean_fitness"] for a, b in zip(h, h[1:]))
    p.p(f"<b>Figure 3.</b> Each pair compares the four retiring members with their replacements. "
        f"The newborn group scored higher in {improvements} of {len(h)-1} transitions.")
    roulette, zero = tests["weighted_roulette"], tests["zero_roulette"]
    shares = lambda values: ", ".join(f"{100*v:.1f}%" for v in values)
    p.p(f"<b>Roulette and age.</b> With fitness weights 1:2:7, {roulette['draws']:,} draws gave "
        f"{shares(roulette['observed'])}. When every score was zero, uniform sampling gave "
        f"{shares(zero['observed'])}. Rewarding only one activation raised its share from 2/6 "
        "to 6/6 by generation 4 for each activation. The two oldest members left each round "
        "in this six-member control.")
    peak = tests["hidden_optimum"]
    off, on = (peak["mutation_rate"][r] for r in ("0.0", "0.3"))
    p.p(f"<b>Missing batch values.</b> In {peak['paired_seeds']} paired runs, no starting batch "
        "lay in the winning interval (96-160, ReLU). After 30 generations, crossover alone "
        f"had reached it in {off['ever_found']}/48 runs. With 30% mutation, {on['ever_found']}/48 "
        f"reached it and {on['final_found']}/48 retained it. Mutation introduced values absent "
        "from both parents.")
    p.end()


def bayes_page(c, data):
    bo, tests = data["bo"], data["bo_validation"]
    p = Page(c, "Bayesian optimization", 3)
    p.p("I used bayesian-optimization with a Matérn 5/2 Gaussian process. The first six trials "
        "covered the log-batch range and used each activation twice. I scaled log batch to [0, 1] "
        "and one-hot encoded activation. Each later trial maximized the predicted validation F1 "
        "plus two standard deviations over untried legal pairs.")
    progress = bo["progress"]
    middle = (len(progress)+1)//2

    def cells(row):
        return [row["trial"], row["batch"], ACT[row["activation"]], f"{row['fitness']:.4f}"]

    p.table(["Trial","B","Activation","Val. F1"]*2,
            [cells(r) + (cells(progress[i+middle]) if i+middle < len(progress) else [""]*4)
             for i,r in enumerate(progress[:middle])], [34,41,81,78]*2, 17)
    winner = max(progress, key=lambda r: r["fitness"])
    p.p(f"<b>Search result.</b> Trial {winner['trial']} returned the highest validation "
        f"F1 ({winner['fitness']:.4f}) at B = {winner['batch']}, {ACT[winner['activation']]}.")
    p.plot(bo_plot, bo, 147)
    guided = [r for r in progress if r["predicted_mean"] is not None]
    outside = sum(abs(r["fitness"]-r["predicted_mean"]) > 2*r["predicted_sd"] for r in guided)
    p.p(f"<b>Figure 4.</b> Observed F1 minus the prediction made before each guided trial. "
        f"{outside}/{len(guided)} scores fell outside the shaded two-standard-deviation band.")
    landscapes = tests["landscapes"]
    hits = ", ".join(f"{r['exact_hits']}/12 at B = {r['true_batch']} ({ACT[r['true_activation']]})"
                     for r in landscapes)
    wins = sum(r["bo_wins"] for r in landscapes)
    p.p("<b>Known optima.</b> I scored all 3,027 pairs on three synthetic objectives to establish "
        "their optima. BO and random search shared six starting points and 18 evaluations per "
        f"seed. BO's exact hits were {hits}. Its best score exceeded random search in {wins}/36 runs.")
    p.p(f"<b>Flat scores.</b> On a constant objective, BO evaluated {tests['flat_unique_trials']} "
        f"distinct pairs with a score range of {tests['flat_score_range']:.1f}. Excluding tried "
        "pairs kept proposals distinct even when all fitness values tied.")
    p.end()


def checks_page(c, data):
    p = Page(c, "Validation, reproduction and next experiments", 4)
    study, model = data["search_validation"], data["model_validation"]
    runs = study["runs"]
    p.p("<b>Equal-budget searches.</b> Each method tried 18 distinct pairs for each of eight "
        "search seeds, with fixed data and SGD seed. BO and random shared six initial pairs. "
        "Random then sampled log-batch size and activation uniformly. GA started with eight members.")
    rows = []
    for key, label in (("ga","GA"), ("bo","BO"), ("random","Random")):
        winners = [r["methods"][key]["winner"] for r in runs]
        scores = [w["fitness"] for w in winners]
        rows.append([label, f"{mean(scores):.4f}", f"{min(scores):.4f}-{max(scores):.4f}",
                     f"{sum(w['activation']=='relu' for w in winners)}/{len(winners)}"])
    p.table(["Method","Mean returned F1","Range across seeds","ReLU selected"],
            rows,[65,133,155,115],17)
    p.plot(search_plot, study, 118)
    lost = sum(max(t["fitness"] for t in r["methods"]["ga"]["trials"])
               > r["methods"]["ga"]["winner"]["fitness"] for r in runs)
    p.p(f"<b>Figure 5.</b> Mean best F1 observed through each evaluation. GA lost its best "
        f"observation before final selection in {lost}/8 runs. BO and random search returned "
        "similar average scores on this split.")
    labels = model["label_control"]
    fast, slow = model["patience_control"]
    p.p(f"<b>Model checks.</b> Shuffling training labels dropped validation F1 from "
        f"{labels['original']['validation_f1']:.4f} to {labels['shuffled']['validation_f1']:.4f}. "
        f"Increasing patience from 12 to 36 epochs raised F1 by {100*fast['f1_change']:.2f} points "
        f"at B = 16 (ReLU) and {100*slow['f1_change']:.2f} at B = 1,024 (sigmoid). The slower "
        "large-batch fit benefited more. Repeating both winners with two fresh SGD seeds "
        "reversed their validation ranking between seeds.")
    p.p("<b>Run the experiments.</b> Use Python 3.13. Place Assignment3-data.zip next to "
        "the scripts. The validation commands check the model, search stability, GA operators "
        "and BO recovery of known optima, respectively.", 4)
    for cmd in ["python -m pip install -r requirements.txt",
                "python prepare_digits.py Assignment3-data.zip data", "python run.py --data data",
                "python validate_model.py --data data", "python validate_search.py --data data",
                "python validate_ga.py > results/ga_validation.json",
                "python validate_bo.py --output results/bo_validation.json", "python build_report.py"]:
        p.text(X+3, p.y-11, cmd, "Courier")
        p.y -= 14
    p.y -= 8
    p.p("<b>With three more months.</b> I would hold out entire writers to test generalization "
        "to new handwriting. I would also vary the search budget and compare validation F1 "
        "at equal numbers of SGD updates, since the cost of one fit depends on batch size.", 3)
    p.end()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--output", type=Path, default=ROOT/"hw4_report.pdf")
    parser.add_argument("--repo-url", default="https://github.com/ZikunZheng1129/mlds490-hw4")
    args = parser.parse_args()
    names = ["ga","bo","final","selection","trials","ga_validation","bo_validation",
             "model_validation","search_validation"]
    data = {n: json.loads((args.results/(n+".json")).read_text()) for n in names}
    c = Canvas(str(args.output), pagesize=letter, pageCompression=1)
    c.setTitle("Assignment 4 - AutoML for handwritten digits")
    c.setAuthor("Zikun Zheng")
    overview(c, data, args.repo_url)
    genetic_page(c, data)
    bayes_page(c, data)
    checks_page(c, data)
    c.save()


if __name__ == "__main__":
    main()
