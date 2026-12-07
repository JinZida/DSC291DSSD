"""The RQ2 tables: where the skill lies (main text), the wrong-year test and the two cuts of one field (appendix).

Reads the saved results (pieces 21, 14 and 22); fits nothing.
Writes report/generated/tab_rq2.tex, tab_wrongyear.tex and tab_ceiling.tex, and prints the numbers that the text quotes.
Run from the repository folder:   python scripts/6_tables/63_make_rq2_tables.py   (or: python run_all.py paper)
"""
from pathlib import Path

import pandas as pd
from cropyield.finetune_results import require_same_run, run_directory

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "generated"
NAMES = {"kenya_oaf": "Kenya", "malawi_oaf_2020": "Malawi 2020", "malawi_2022": "Malawi 2022",
         "malawi_2023": "Malawi 2023", "zimbabwe_2024": "Zimbabwe 2024", "zimbabwe_lacuna": "Zimbabwe Lacuna",
         "tanzania_oaf": "Tanzania", "zambia_oaf": "Zambia", "rwanda_oaf": "Rwanda"}
TOP, SPECTRAL, PLACE = "L4", "L2", "L1"


def minus(text):
    return text.replace("-", "$-$")


def number(value, digits=2):
    """0.41, and a value that rounds to zero without a sign."""
    text = f"{value:.{digits}f}"
    return minus("0." + "0" * digits if float(text) == 0 else text)


def with_interval(value, low, high, digits=2, sign=False, bold=False):
    plus = "+" if sign else ""
    text = minus(f"{value:{plus}.{digits}f} [{low:{plus}.{digits}f}, {high:{plus}.{digits}f}]")
    return f"\\textbf{{{text}}}" if bold else text


# ---------------------------------------------------------------- the main table

def table_where(metrics, pooled, top_arm=TOP):
    m = metrics.set_index(["data_set", "arm"])
    mean = pooled[pooled.scope == "all fields"].set_index(["arm", "score"])
    lines = [r"\begin{table}[!htbp]",
             r"\caption{RQ2. Where the skill of the top stack lies, per survey: the share $s$ of the yield variance "
             r"between villages, $R^2$ between and inside villages, and the rank correlation inside villages for "
             r"three rungs of the ladder.}",
             r"\label{tab:rq2}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{@{}lrrrrrl@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{$R^2$, top stack} & \multicolumn{3}{c}{Rank inside villages} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
             rf"Survey & $s$ & betw. & inside & \texttt{{L1}} & \texttt{{L2}} & \texttt{{{top_arm}}} [95\,\%] \\", r"\midrule"]
    for data_set, name in NAMES.items():
        top = m.loc[(data_set, top_arm)]
        lines.append(f"{name} & {number(top.s)} & {number(top.r2_between)} & {number(top.r2_inside)} & "
                     f"{number(m.loc[(data_set, PLACE), 'rank_inside'])} & "
                     f"{number(m.loc[(data_set, SPECTRAL), 'rank_inside'])} & "
                     f"{with_interval(top.rank_inside, top.rank_inside_low, top.rank_inside_high)} \\\\")
    rank = mean.loc[(top_arm, "rank_inside")]
    lines += [r"\midrule",
              f"Mean of nine & {number(mean.loc[(top_arm, 's'), 'value'])} & {number(mean.loc[(top_arm, 'r2_between'), 'value'])} & "
              f"{number(mean.loc[(top_arm, 'r2_inside'), 'value'])} & {number(mean.loc[(PLACE, 'rank_inside'), 'value'])} & "
              f"{number(mean.loc[(SPECTRAL, 'rank_inside'), 'value'])} & "
              f"{with_interval(rank.value, rank.low, rank.high)} \\\\",
              r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize \texttt{L1}: place and year; \texttt{L2}: with spectral "
              rf"features; \texttt{{{top_arm}}}: the top stack. " r"$R^2 = s\,R^2_{\text{between}} + (1-s)\,R^2_{\text{inside}}$. "
              r"Rank: village-seasons of three or more fields. 95\,\% intervals from 2,000 re-draws of villages.}",
              r"\end{table}"]
    (OUT / "tab_rq2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the appendix tables

def table_wrong_year(ranks, pairs, pooled):
    r = ranks.set_index(["data_set", "model"])
    p = pairs.set_index(["data_set", "model", "a", "b"])
    mean = pooled.set_index(["model", "what"])
    lines = [r"\begin{table*}[!htbp]",
             r"\caption{RQ2. Within-village rank using imagery from the target season and the same months one year earlier. "
             r"The shuffled score is the mean rank from 20 permutations of target-season predictions within each "
             r"village-season of each test fold.}",
             r"\label{tab:wrongyear}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrrllrrl@{}}", r"\toprule",
             r" & & \multicolumn{5}{c}{Ridge regression} & \multicolumn{3}{c}{Boosted trees} \\",
             r"\cmidrule(lr){3-7}\cmidrule(l){8-10}",
             r"Survey & Fields & this & last & shuffled & this $-$ last [95\,\%] & last $-$ shuffled [95\,\%] & this & "
             r"last & this $-$ last [95\,\%] \\", r"\midrule"]
    for data_set, name in NAMES.items():
        cells = [name, f"{int(r.loc[(data_set, 'M'), 'fields']):,}"]
        ridge = r.loc[(data_set, "M")]
        cells += [number(ridge.true), number(ridge.wrong), number(ridge.shuffle)]
        for a, b in [("true", "wrong"), ("wrong", "shuffle")]:
            row = p.loc[(data_set, "M", a, b)]
            cells.append(with_interval(row.difference, row.low, row.high, sign=True, bold=row.p_holm < 0.05))
        trees = r.loc[(data_set, "G")]
        row = p.loc[(data_set, "G", "true", "wrong")]
        cells += [number(trees.true), number(trees.wrong),
                  with_interval(row.difference, row.low, row.high, sign=True, bold=row.p_holm < 0.05)]
        lines.append(" & ".join(cells) + r" \\")
    cells = ["Mean of nine", ""]
    cells += [number(mean.loc[("M", what), "value"]) for what in ["true", "wrong", "shuffle"]]
    for what in ["true - wrong", "wrong - shuffle"]:
        row = mean.loc[("M", what)]
        cells.append(with_interval(row.value, row.low, row.high, sign=True, bold=bool(row.low > 0 or row.high < 0)))
    row = mean.loc[("G", "true - wrong")]
    cells += [number(mean.loc[("G", "true"), "value"]), number(mean.loc[("G", "wrong"), "value"]),
              with_interval(row.value, row.low, row.high, sign=True, bold=bool(row.low > 0 or row.high < 0))]
    lines += [r"\midrule", " & ".join(cells) + r" \\", r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Both fits use the same fields, labels and folds, with "
              r"twelve bands and five indices from months clear in both years. We exclude Kenya and Rwanda in 2016 "
              r"because each field has at most one matched month in 2015. Field counts cover all matched fields. "
              r"Ranks use village-seasons with three or more fields. Bold denotes Holm-corrected $p<0.05$ over nine "
              r"surveys or a pooled interval excluding zero. See \texttt{21\_why.py} and \texttt{22\_where.py}.}",
              r"\end{table*}"]
    (OUT / "tab_wrongyear.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_ceiling(ceiling, top_arm=TOP):
    c = ceiling[ceiling.arm == top_arm].set_index(["data_set", "scope"])
    parts = {"all": "all fields", "inside": "inside villages"}
    lines = [r"\begin{table}[!htbp]",
             r"\caption{RQ2. Estimated label reliability from paired crop cuts and the share of that estimate "
             r"reached by the top stack.}",
             r"\label{tab:ceiling}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{@{}llrrlrl@{}}", r"\toprule",
             r"Survey & Part & Fields & $r$ & Reliability & $R^2$ & Share [95\,\%] \\", r"\midrule"]
    for data_set in ["zimbabwe_2024", "malawi_2023"]:
        for scope, part in parts.items():
            row = c.loc[(data_set, scope)]
            lines.append(f"{NAMES[data_set] if scope == 'all' else ''} & {part} & {int(row.fields):,} & {number(row.r)} & "
                         f"{number(row.reliability)} & {number(row.r2)} & "
                         f"{with_interval(row.share, row.share_low, row.share_high)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize $r$: correlation of the two cuts. Reliability: $2r/(1+r)$ "
              r"in Zimbabwe 2024, where the label is the mean of two boxes; $r$ in Malawi 2023, where the label is the "
              r"first cut alone. Share: $R^2$ of the top stack on these "
              r"fields over the reliability. Inside: village-seasons of three or more fields, means taken out.}",
              r"\end{table}"]
    (OUT / "tab_ceiling.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the numbers that the text quotes

def print_numbers(metrics, pooled, steps, parts, ranks, pairs, wrong_pooled, ceiling, twins, ladder_steps):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    top = metrics[metrics.arm == TOP].set_index("data_set").loc[list(NAMES)]
    print("\n== top stack per survey")
    print(top[["s", "r2", "part_between", "part_inside", "r2_between", "r2_inside", "rank_inside"]].round(3).to_string())
    print("squared rank against R2 inside:")
    print(pd.DataFrame({"rank_squared": top.rank_inside ** 2, "r2_inside": top.r2_inside}).round(3).to_string())
    for scope in pooled.scope.unique():
        print(f"\n== mean of nine, {scope}")
        table = pooled[pooled.scope == scope]
        print(table.pivot(index="arm", columns="score", values="value").round(3).to_string())
        print(table[table.arm.isin([PLACE, SPECTRAL, TOP]) & table.score.isin(["part_between", "part_inside", "rank_inside",
              "between_minus_inside"])].round(3).to_string(index=False))
    print("\n== steps of the ladder, mean of nine (all fields)")
    wanted = steps[(steps.scope == "all fields") & steps.score.isin(["part_between", "part_inside", "rank_inside"])]
    print(wanted.round(3).to_string(index=False))
    print("\n== between part minus inside part, top stack")
    print(parts[parts.arm == TOP].round(3).to_string(index=False))
    rank_steps = ladder_steps[ladder_steps.a.isin([SPECTRAL, TOP]) & ladder_steps.b.isin([PLACE, SPECTRAL])]
    print("\n== rank inside: clear steps per pair (Holm < 0.05, of 9)")
    print(rank_steps.assign(clear=rank_steps.rank_inside_p_holm < 0.05).groupby(["a", "b"]).clear.sum().to_string())
    print("\n== wrong year: clear this - last (Holm < 0.05) and last - shuffle")
    clear = pairs.assign(clear=pairs.p_holm < 0.05, plain=pairs.p < 0.05)
    print(clear.groupby(["model", "a", "b"])[["clear", "plain"]].sum().to_string())
    print(clear[(clear.a == "true") & (clear.b == "wrong") & clear.clear][["data_set", "model", "difference"]].round(3).to_string(index=False))
    print(wrong_pooled.round(3).to_string(index=False))
    print("\n== two cuts")
    print(ceiling[["data_set", "scope", "arm", "fields", "r", "reliability", "reliability_low", "reliability_high", "r2",
                   "share", "share_low", "share_high"]].round(3).to_string(index=False))
    print("\n== the same pictures as a neighbour of the village-season")
    print(twins.round(3).to_string(index=False))


def main():
    metrics = pd.read_csv(RESULTS / "14_ladder/metrics.csv")
    ladder_steps = pd.read_csv(RESULTS / "14_ladder/steps.csv")
    pooled = pd.read_csv(RESULTS / "22_where/pooled.csv")
    steps = pd.read_csv(RESULTS / "22_where/pooled_steps.csv")
    parts = pd.read_csv(RESULTS / "22_where/between_minus_inside.csv")
    wrong_pooled = pd.read_csv(RESULTS / "22_where/wrong_year_pooled.csv")
    ceiling = pd.read_csv(RESULTS / "22_where/ceiling.csv")
    twins = pd.read_csv(RESULTS / "22_where/same_pictures.csv")
    ranks = pd.read_csv(RESULTS / "21_why/wrong_year.csv")
    pairs = pd.read_csv(RESULTS / "21_why/pairs.csv")

    table_where(metrics, pooled)
    table_wrong_year(ranks, pairs, wrong_pooled)
    table_ceiling(ceiling)
    print("wrote tab_rq2.tex, tab_wrongyear.tex, tab_ceiling.tex in", OUT)
    print_numbers(metrics, pooled, steps, parts, ranks, pairs, wrong_pooled, ceiling, twins, ladder_steps)


if __name__ == "__main__":
    require_same_run(run_directory(RESULTS), RESULTS / "14_ladder", RESULTS / "22_where")
    main()
