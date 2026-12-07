"""The RQ3 tables: the three targets for the stack and its 8 linear heads; the stack per survey; its weights.

Reads the saved results (pieces 31 and 32); fits nothing. Writes to report/generated/:
    tab_rq3.tex          main text: the three targets and their paired differences (stack + 8 heads, mean of 9)
    tab_targets.tex      appendix: the stack per survey
    tab_weights.tex      appendix: which models the stack trusts in a held-out country
Run from the repository folder:   python scripts/6_tables/64_make_rq3_table.py
(or: python run_all.py paper)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "generated"
NAMES = {"kenya_oaf": "Kenya", "malawi_oaf_2020": "Malawi 2020", "malawi_2022": "Malawi 2022",
         "malawi_2023": "Malawi 2023", "zimbabwe_2024": "Zimbabwe 2024", "zimbabwe_lacuna": "Zimbabwe Lacuna",
         "tanzania_oaf": "Tanzania", "zambia_oaf": "Zambia", "rwanda_oaf": "Rwanda"}
INPUTS = {"A1": "Seasonal indices", "M": "Monthly bands", "P": "Presto", "GL": "Galileo-tiny",
          "GB": "Galileo-base", "OE": "OlmoEarth", "AE": "AlphaEarth", "TS": "TESSERA"}


def signed(value):
    """+0.068 or $-$0.008 (a true minus sign in LaTeX)."""
    return f"{value:+.3f}".replace("-", "$-$")


def interval(value, low, high, bold):
    """+0.068 [+0.047, +0.090], bold when `bold`."""
    text = f"{signed(value)} [{signed(low)}, {signed(high)}]"
    return f"\\textbf{{{text}}}" if bold else text


def difference(row):
    """A paired difference of piece 31 (one survey): bold when clear after Holm over the 9 surveys."""
    return interval(row.difference, row.low, row.high, row.p_holm < 0.05)


def clear(row):
    """The 95 % interval of a pooled difference excludes 0."""
    return row.low > 0 or row.high < 0


def targets_table(p32):
    """The main table of RQ3: the three targets for the stack and each of the 8 heads, and the paired differences."""
    lines = [r"\begin{table*}[!htbp]",
             r"\caption{Spearman correlations of observed and predicted field deviations for the stack and its "
             r"eight ridge heads. Each estimate gives the nine surveys equal weight. Differences compare the "
             r"fits on the same fields and include pointwise "
             r"95\,\% intervals from 2,000 paired village resamples within each survey. Bold intervals exclude zero.}",
             r"\label{tab:rq3}", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lrrrlll@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{Held-out country} & Local spatial folds \\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-7}",
             r"Model & Tonnes & z-score & Centred & z-score $-$ tonnes & Centred $-$ tonnes & "
             r"Centred $-$ tonnes \\", r"\midrule"]
    for inp, name in [("S", "Stack of the eight")] + list(INPUTS.items()):
        ranks = [p32.loc[("country", inp, model, "rank_inside"), "mean"] for model in ["tonnes", "z", "c"]]
        gains = [p32.loc[(setting, inp, model, "rank_inside")] for setting, model in
                 [("country", "z - tonnes"), ("country", "c - tonnes"), ("village", "c - tonnes")]]
        cells = [f"{r:.3f}" for r in ranks] + [interval(g["mean"], g.low, g.high, clear(g)) for g in gains]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
        if inp == "S":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\footnotesize The centred fit centres inputs and yields and "
              r"restricts training to village-seasons with at least three fields in the outer training set. "
              r"Country holdouts retain Burundi and Uganda for training. Local fits use buffered folds 1--4 within "
              r"each survey.}", r"\end{table*}"]
    (OUT / "tab_rq3.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def stack_table():
    """The stack in a held-out country, per survey: tonnes, z-score, centred, and the two differences."""
    ranks = pd.read_csv(RESULTS / "31_targets/ranks.csv")
    ranks = ranks[ranks.setting == "country"].set_index(["data_set", "arm"])
    fam = pd.read_csv(RESULTS / "31_targets/families.csv")
    fam = fam[(fam.setting == "country") & (fam.b == "S")].set_index(["data_set", "a"])
    pooled = pd.read_csv(RESULTS / "32_transfer_split/pooled.csv")
    pooled = pooled[(pooled.setting == "country") & (pooled.input == "S") & (pooled.score == "rank_inside")]
    pooled = pooled.set_index("model")
    lines = [r"\begin{table}[!htbp]",
             r"\caption{Rank correlation of observed and predicted field deviations for the stack in each "
             r"survey of a held-out country. "
             r"Differences include 95\,\% intervals from 2,000 paired village resamples.}",
             r"\label{tab:targets}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{1.9pt}",
             r"\begin{tabular}{@{}lrrrll@{}}", r"\toprule",
             r"Survey & Tonnes & z-score & Centred & z $-$ tonnes & Centred $-$ tonnes \\", r"\midrule"]
    for data_set, name in NAMES.items():
        t, z, c = (ranks.loc[(data_set, arm), "rank_inside"] for arm in ["S", "Sz", "Sc"])
        lines.append(f"{name} & {t:.3f} & {z:.3f} & {c:.3f} & {difference(fam.loc[(data_set, 'Sz')])} & "
                     f"{difference(fam.loc[(data_set, 'Sc')])} \\\\")
    z_minus, c_minus = pooled.loc["z - tonnes"], pooled.loc["c - tonnes"]
    lines += [r"\midrule",
              f"Mean of 9 & {pooled.loc['tonnes', 'mean']:.3f} & {pooled.loc['z', 'mean']:.3f} & "
              f"{pooled.loc['c', 'mean']:.3f} & "
              f"{interval(z_minus['mean'], z_minus.low, z_minus.high, clear(z_minus))} & "
              f"{interval(c_minus['mean'], c_minus.low, c_minus.high, clear(c_minus))} \\\\",
              r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Bold survey differences pass Holm correction across "
              r"nine surveys within each contrast. The last row weights surveys equally and bold intervals exclude zero.}",
              r"\end{table}"]
    (OUT / "tab_targets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def weights_table():
    """Which models the stack trusts in a held-out country: the weight of each model in the stack on tonnes and on
    the centred target, mean and range over the 6 fits, one per held-out country (piece 31, weights.csv)."""
    w = pd.read_csv(RESULTS / "31_targets/weights.csv")
    w = w[(w.run == "new") & (w.setting == "country") & w["stack"].isin(["S", "Sc"])]
    w = w.groupby(["stack", "input"]).weight.agg(["mean", "min", "max"])
    lines = [r"\begin{table}[!htbp]",
             r"\caption{Weights of the eight ridge heads in the stack, as means and ranges across the six country "
             r"holdouts. Each fit uses spatial out-of-fold predictions to estimate nonnegative weights and a free "
             r"intercept. The weights have no sum constraint. Correlated heads can exchange weight, limiting "
             r"interpretation of any single coefficient.}",
             r"\label{tab:weights}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lll@{}}", r"\toprule",
             r"Model & Tonnes & Centred \\", r"\midrule"]
    for inp, name in INPUTS.items():
        lines.append(f"{name} & " + " & ".join(f"{w.loc[(k, inp), 'mean']:.2f} [{w.loc[(k, inp), 'min']:.2f}, "
                                                f"{w.loc[(k, inp), 'max']:.2f}]" for k in ["S", "Sc"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "tab_weights.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    targets_table(pd.read_csv(RESULTS / "32_transfer_split/pooled.csv").set_index(["setting", "input", "model",
                                                                                  "score"]))
    stack_table()
    weights_table()
    print("wrote tab_rq3.tex, tab_targets.tex and tab_weights.tex in", OUT)


if __name__ == "__main__":
    main()
