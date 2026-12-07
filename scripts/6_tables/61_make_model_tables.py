"""The tables of the models: the seven frozen foundation models beside each other (main text) and the
fine-tuning protocol of Presto (appendix).

Reads the saved results (piece 14 for the scores of the members, piece 15
for the network, the recipe, the gradient steps and the validation and test gains); fits nothing.
What a model was pre-trained on is taken from its paper (DESCRIPTION below, with the place in the paper); what we
give it is the stamp of each stored vector table (receipt of piece 12). Width and scores are read from the results.
Writes report/generated/tab_models.tex and tab_finetune.tex, and prints the numbers that the text quotes.
Run from the repository folder:   python scripts/6_tables/61_make_model_tables.py   (or: python run_all.py paper)
"""
import json
from pathlib import Path

import pandas as pd
from cropyield.finetune_results import require_same_run, run_directory

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
RESULTS = ROOT / "results"
FACTS = RESULTS / "15_finetune_facts"
OUT = ROOT / "report" / "generated"

# code: (name with its citation, encoder, pre-training, what the encoder reads, width, parameters)
# What the encoder reads: the stamp of each stored vector table (receipt of piece 12).
# Parameters: Presto from the code (piece 15, network.csv). Galileo: its Table 12 (0.8 M, 5.3 M, 85.0 M; read
# through a summary of the page, confirm by eye before submission). OlmoEarth: its Table 1. AlphaEarth: its
# Section 3 ("~480M parameter" variant). TESSERA: its Table 2 gives 30.2 M, a footnote of its Section 4.2 45.7 M.
DESCRIPTION = {
    "P": (r"Presto~\cite{Tseng2024}", "transformer on the time series of a pixel", "masked reconstruction",
          "clearest pass per season month", 128, "0.4 M"),   # encoder has 404,160 parameters before training
    "GL": (r"Galileo-tiny~\cite{tseng2025galileo}", "vision transformer", "masked modelling in latent space",
           "clearest pass per season month", 192, "5.3 M"),
    "GB": (r"Galileo-base~\cite{tseng2025galileo}", "vision transformer", "masked modelling in latent space",
           "clearest pass per season month", 768, "85 M"),
    "OE": (r"OlmoEarth-tiny~\cite{olmoearth2025}", "vision transformer", "masked modelling in latent space",
           "every Sentinel-2 pass, 12 bands", 192, "6.2 M"),
    "MK": (r"Random filters~\cite{Rolf2021}", "one layer of random convolutions", "none",
           "Sentinel-2 image windows", 1024, "none trained"),
    "AE": (r"AlphaEarth~\cite{brown2025}", "attention and convolution over space and time",
           "reconstruction of many sources", "annual map: optical, radar and further sources", 64,
           r"$\approx$480 M"),
    "TS": (r"TESSERA~\cite{tessera2025}", "transformers on the time series of a pixel", "Barlow Twins",
           "annual map: Sentinel-1 and Sentinel-2", 128, "30--46 M"),
}
ORDER = ["P", "GL", "GB", "OE", "MK", "AE", "TS"]
NAMES = {"kenya_oaf": "Kenya", "malawi_oaf_2020": "Malawi 2020", "malawi_2022": "Malawi 2022",
         "malawi_2023": "Malawi 2023", "zimbabwe_2024": "Zimbabwe 2024", "zimbabwe_lacuna": "Zimbabwe Lacuna",
         "tanzania_oaf": "Tanzania", "zambia_oaf": "Zambia", "rwanda_oaf": "Rwanda"}


def minus(text):
    return text.replace("-", "$-$")


def millions(value):
    return f"{value / 1e6:.1f} M"


def alone(metrics, arm):
    """Median over the surveys of the scores of one member on its own: (R2, rank inside villages, surveys)."""
    part = metrics[metrics.arm == arm]
    return part.r2.median(), part.rank_inside.median(), len(part)


# ---------------------------------------------------------------- the seven frozen models

def table_models(metrics, recipe=None):
    if recipe is not None:
        assert DESCRIPTION["P"][4] == recipe["width"]        # the width of Presto is that of the code
        assert DESCRIPTION["P"][5] == millions(recipe["encoder_numbers"])
    lines = [r"\begin{table*}[!htbp]",
             r"\caption{The seven frozen representations of the ladder. Each stored vector receives a ridge head. "
             r"The last two columns give the median score across surveys for each model on its own.}",
             r"\label{tab:models}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}ll>{\RaggedRight}p{3.0cm}>{\RaggedRight}p{2.6cm}>{\RaggedRight}p{4.3cm}rrrr@{}}",
             r"\toprule",
             r" & Model & Encoder & Pre-training & What the encoder reads & Width & Parameters & $R^2$ & Rank \\",
             r"\midrule",
             r"\multicolumn{9}{@{}l}{\emph{Seasonal representations from Sentinel-2 imagery}} \\"]
    for code in ORDER:
        name, encoder, training, reads, width, size = DESCRIPTION[code]
        if code == "AE":
            lines += [r"\addlinespace",
                      r"\multicolumn{9}{@{}l}{\emph{Annual maps released by their authors, from more sensors and "
                      r"the whole calendar year}} \\"]
        r2, rank, surveys = alone(metrics, code)
        mark = rf"\rlap{{$^{{{surveys}}}$}}" if surveys < len(NAMES) else ""
        lines.append(f"\\texttt{{{code}}} & {name} & {encoder} & {training} & {reads} & {width:,} & {size} & "
                     f"{r2:.2f}{mark} & {rank:.2f}{mark} \\\\")
    lines += [r"\addlinespace", r"\multicolumn{9}{@{}l}{\emph{For comparison}} \\"]
    r2, rank, _ = alone(metrics, "M")
    lines.append(r"\texttt{M} & Monthly ridge & none & none & monthly band medians and indices, harvest calendar year & "
                 f"180 & --- & {r2:.2f} & {rank:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{0.96\linewidth}{\scriptsize Width: the length of the vector of one field (for "
              r"\texttt{M}, the number of columns). Encoder parameter counts come from the source papers or, "
              r"for Presto, from the untrained architecture in our code. TESSERA reports two counts. "
              r"$R^2$ and within-village rank correlation pool predictions on spatial folds 1--4. "
              r"Superscripts give the number of surveys when fewer than nine are available.}",
              r"\end{table*}"]
    (OUT / "tab_models.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the fine-tuning protocol

def sci(value):
    """0.0003 -> $3\\times10^{-4}$; 0, and 0.01 and larger, as they are."""
    if value == 0 or value >= 0.01:
        return f"{value:g}"
    mantissa, exponent = f"{value:.0e}".split("e")
    power = f"10^{{{int(exponent)}}}"
    return f"${power}$" if mantissa == "1" else f"${mantissa}\\times{power}$"


def values(grid, key):
    """The values of one knob over the settings, in rising order."""
    return ", ".join(sci(v) for v in sorted({setting[key] for setting in grid.values()}))


def table_finetune(recipe, network, steps):
    base, grid = recipe["base"], recipe["grid"]
    parts = network.set_index("part")
    fixed = int(parts.loc[["month_embed", "pos_embed"], "numbers"].sum())
    adam = sum(setting["optimizer"] == "adam" for setting in grid.values())
    per_epoch = steps.steps_per_epoch
    rows = [("Encoder", f"Presto: {recipe['blocks']} transformer blocks, width {recipe['width']}, "
                        f"{recipe['heads']} heads, MLP width {recipe['mlp_width']}"),
            ("Input", f"$c$ months with a clear image ({int(steps.months_least.min())} to 12): "
                      f"$1+{len(recipe['band_groups'])}c$ tokens"),
            ("Parameters", f"{recipe['encoder_numbers']:,} in the encoder, {recipe['head_numbers']} in the head"),
            ("Trained", f"all but two fixed tables ({fixed:,}): the month and the place in the series"),
            ("Head", f"dropout, linear {recipe['width']} $\\to$ 1; starts at the ridge head of \\texttt{{P0}}"),
            ("Target and loss", "$z$-score of the yield (training mean and SD); mean squared error"),
            ("Optimizer", f"AdamW; Adam with an $L_2$ penalty in {adam} settings"),
            ("Learning rate", f"{values(grid, 'lr')} (base {sci(base['lr'])}); "
                              f"head $\\times${recipe['head_lr_factor']:g}"),
            ("Weight decay", f"{values(grid, 'weight_decay')} (base {sci(base['weight_decay'])})"),
            ("Dropout", f"{values(grid, 'dropout')} (base {base['dropout']:g})"),
            ("Gradient", f"clipped to length {recipe['grad_clip']:g}"),
            ("Batch", f"{recipe['batch_size']['default']} fields; {recipe['batch_size']['more_than_5000_fields']} in Kenya"),
            ("Epochs", f"at most {recipe['epochs']}; chosen with the setting on the inner folds"),
            ("Steps", f"{int(per_epoch.min())} to {int(per_epoch.max())} per epoch; "
                      f"{int(steps.steps.min()):,} to {int(steps.steps.max()):,} in a final fit"),
            ("Settings", f"{len(grid)}: the base, and one knob changed at a time"),
            ("Seeds", f"{len(recipe['seeds'])}; the prediction is their mean")]
    lines = [r"\begin{table}[!htbp]",
             r"\caption{Fine-tuning of Presto (\texttt{PF}): the network and one training run "
             r"(\texttt{src/cropyield/finetune.py}).}",
             r"\label{tab:finetune}", r"\centering\scriptsize",
             r"\begin{tabular}{@{}l>{\RaggedRight\arraybackslash}p{6.0cm}@{}}", r"\toprule"]
    lines += [f"{name} & {value} \\\\" for name, value in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_finetune.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the numbers of the text

def quoted(metrics, recipe, network, steps, promised, summary, chosen):
    print("\n--- network")
    print(network.to_string(index=False))
    print(f"encoder {recipe['encoder_numbers']:,}; trained {recipe['encoder_trained']:,}; head {recipe['head_numbers']}")
    print("\n--- steps of the final fits, per survey (median of the four folds)")
    by = steps.groupby("data_set").agg(train=("train", "median"), per_epoch=("steps_per_epoch", "median"),
                                       epochs=("epochs", "median"), least=("steps", "min"), most=("steps", "max"),
                                       months=("months_median", "first"), tokens=("tokens_median", "first"))
    print(by.to_string())
    print(f"steps per epoch {steps.steps_per_epoch.min()} to {steps.steps_per_epoch.max()}; steps of a fit "
          f"{steps.steps.min()} to {steps.steps.max()}, median {steps.steps.median():.0f}; fits with fewer than 100 "
          f"steps: {(steps.steps < 100).sum()} of {len(steps)}; train fields {steps.train.min()} to {steps.train.max()}")
    print("\n--- settings chosen by the final fits")
    print(chosen[chosen.level == "outer"].to_string(index=False))
    print("\n--- promised (validation folds) and delivered (test folds), RMSE change in %")
    print(promised.round(2).to_string(index=False))
    each = promised[promised.data_set != "pooled"]
    print(f"validation better than frozen in {(each.validation < 0).sum()} of {len(each)}; test better in "
          f"{(each.test < 0).sum()}, clear in {(each.test_p_holm < 0.05).sum()}; test at least as good as promised in "
          f"{(each.test <= each.validation).sum()}")
    print("\n--- single members, median over the surveys")
    for arm in ["A1", "M", "G", *ORDER, "PF"]:
        r2, rank, surveys = alone(metrics, arm)
        print(f"{arm:3s} R2 {r2:.3f}  rank inside {rank:.3f}  ({surveys} surveys)")
    frozen = [alone(metrics, arm)[0] for arm in ORDER]
    print(f"frozen models: median R2 from {min(frozen):.2f} to {max(frozen):.2f}")
    print("\n--- how alike are the members (correlation of test predictions, mean over surveys and pairs)")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    run = run_directory(RESULTS, ("chosen.csv",))
    require_same_run(run, RESULTS / "14_ladder", FACTS)
    OUT.mkdir(exist_ok=True)
    print("Fine-tuning choices from", run)
    metrics = pd.read_csv(RESULTS / "14_ladder/metrics.csv")
    recipe = json.loads((FACTS / "recipe.json").read_text())
    network, steps = pd.read_csv(FACTS / "network.csv"), pd.read_csv(FACTS / "steps.csv")
    table_models(metrics, recipe)
    table_finetune(recipe, network, steps)
    quoted(metrics, recipe, network, steps, pd.read_csv(FACTS / "promised.csv"),
           pd.read_csv(FACTS / "agreement_summary.csv"),
           pd.read_csv(run / "chosen.csv"))
    print("\ntables in", OUT)
