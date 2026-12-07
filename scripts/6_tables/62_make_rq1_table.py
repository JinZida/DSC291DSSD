"""The RQ1 table: R2 of each rung of the ladder per survey, and what each satellite rung adds (paired RMSE change).

Reads the saved results (piece 14); fits nothing.
Writes report/generated/tab_rq1.tex.   Run from the repository folder:   python scripts/6_tables/62_make_rq1_table.py   (or: python run_all.py paper)
"""
from pathlib import Path

import pandas as pd
from cropyield.finetune_results import require_same_run, run_directory

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
RESULTS = ROOT / "results" / "14_ladder"
OUT = ROOT / "report" / "generated" / "tab_rq1.tex"
NAMES = {"kenya_oaf": "Kenya", "malawi_oaf_2020": "Malawi 2020", "malawi_2022": "Malawi 2022",
         "malawi_2023": "Malawi 2023", "zimbabwe_2024": "Zimbabwe 2024", "zimbabwe_lacuna": "Zimbabwe Lacuna",
         "tanzania_oaf": "Tanzania", "zambia_oaf": "Zambia", "rwanda_oaf": "Rwanda"}
STEPS = ["L0", "L1", "L2", "L3", "L4"]
ADDS = [("L2", "L1"), ("L3", "L2"), ("L4", "L3")]


def minus(text):
    return text.replace("-", "$-$")


def percent_interval(point, low, high):
    def formatted(value):
        return f"{value:+.1f}" if round(value, 1) else "0.0"
    return minus(f"{formatted(point)} [{formatted(low)}, {formatted(high)}]")


def change(row):
    """-4.1 [-6.0, -2.3] in %, bold when clear after Holm."""
    text = percent_interval(row.rmse_change_percent, row.rmse_change_percent_low, row.rmse_change_percent_high)
    return f"\\textbf{{{text}}}" if row.rmse_p_holm < 0.05 else text


def main(rungs=STEPS):
    metrics = pd.read_csv(RESULTS / "metrics.csv").set_index(["data_set", "arm"])
    steps = pd.read_csv(RESULTS / "steps.csv").set_index(["data_set", "a", "b"])
    pooled = pd.read_csv(RESULTS / "pooled.csv").set_index(["a", "b"])
    adds_to_show = [(a, b) for a, b in ADDS if a in rungs]
    labels = [r"\texttt{L0} place", r"\texttt{L1} + year", r"\texttt{L2} + spectral",
              r"\texttt{L3} + frozen$^\dagger$", r"\texttt{L4} + fine-tuned"]
    additions = ["+ spectral", r"+ frozen$^\dagger$", "+ fine-tuned"]
    last_score = 2 + len(rungs)

    lines = [r"\begin{table*}[!htbp]",
             r"\caption{RQ1. Each rung of the ladder is scored on the same four spatial cluster folds. Columns give "
             r"out-of-sample $R^2$ and the change in RMSE (\%) as each satellite rung is added. Negative changes "
             r"indicate lower error. 95\,\% intervals use 2,000 paired re-draws of villages.}",
             r"\label{tab:rq1}", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{@{}lr" + "r" * len(rungs) + "l" * len(adds_to_show) + r"@{}}", r"\toprule",
             rf" & & \multicolumn{{{len(rungs)}}}{{c}}{{Stack $R^2$}} & \multicolumn{{{len(adds_to_show)}}}{{c}}"
             r"{RMSE change against the rung below (\%)} \\",
             rf"\cmidrule(lr){{3-{last_score}}}\cmidrule(l){{{last_score+1}-{last_score+len(adds_to_show)}}}",
             " & ".join(["Survey", "Fields", *labels[:len(rungs)], *additions[:len(adds_to_show)]]) + r" \\",
             r"\midrule"]
    for data_set, name in NAMES.items():
        r2 = " & ".join(minus(f"{metrics.loc[(data_set, step), 'r2']:.3f}") for step in rungs)
        adds = " & ".join(change(steps.loc[(data_set, a, b)]) for a, b in adds_to_show)
        lines.append(f"{name} & {int(metrics.loc[(data_set, 'L0'), 'n_fields']):,} & {r2} & {adds} \\\\")
    median = " & ".join(f"{metrics.xs(step, level='arm').r2.median():.3f}" for step in rungs)
    pooled_adds = []
    for a, b in adds_to_show:
        row = pooled.loc[(a, b)]
        text = percent_interval(row.percent, row.low, row.high)
        pooled_adds.append(f"\\textbf{{{text}}}" if (row.high < 0 or row.low > 0) else text)
    lines += [r"\midrule", f"Median / pooled & & {median} & {' & '.join(pooled_adds)} \\\\", r"\bottomrule",
              r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Bold = a clear gain or loss: Holm-corrected $p<0.05$ over the nine surveys, "
              r"or, in the last row, a pooled interval that excludes zero. Last row: the median $R^2$ of the nine surveys, "
              r"and the mean relative RMSE change over the nine surveys. $\dagger$ includes two annual embedding "
              r"products. Annual embeddings and calendar-year spectral features can include post-harvest imagery.}",
              r"\end{table*}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    require_same_run(run_directory(RESULTS.parent), RESULTS)
    main()
