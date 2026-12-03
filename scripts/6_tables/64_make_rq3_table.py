"""The RQ3 table: the three targets in a held-out country, per data set and pooled.

Reads the saved results (pieces 31 and 32); fits nothing.
Writes report/generated/tab_targets.tex.   Run from the repository folder:   python scripts/6_tables/64_make_rq3_table.py   (or: python run_all.py paper)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "generated" / "tab_targets.tex"
NAMES = {"kenya_oaf": "Kenya", "malawi_oaf_2020": "Malawi 2020", "malawi_2022": "Malawi 2022",
         "malawi_2023": "Malawi 2023", "zimbabwe_2024": "Zimbabwe 2024", "zimbabwe_lacuna": "Zimbabwe Lacuna",
         "tanzania_oaf": "Tanzania", "zambia_oaf": "Zambia", "rwanda_oaf": "Rwanda"}


def difference(row):
    """+0.068 [0.047, 0.090], bold when clear after Holm."""
    text = f"{row.difference:+.3f} [{row.low:+.3f}, {row.high:+.3f}]"
    return f"\\textbf{{{text}}}" if row.p_holm < 0.05 else text


def main():
    ranks = pd.read_csv(RESULTS / "31_targets/ranks.csv")
    ranks = ranks[ranks.setting == "country"].set_index(["data_set", "arm"])
    fam = pd.read_csv(RESULTS / "31_targets/families.csv")
    fam = fam[(fam.setting == "country") & (fam.b == "GL")].set_index(["data_set", "a"])
    pooled = pd.read_csv(RESULTS / "32_transfer_split/pooled.csv")
    pooled = pooled[(pooled.setting == "country") & (pooled.input == "GL") & (pooled.score == "rank_inside")]
    pooled = pooled.set_index("model")

    lines = [r"\begin{table*}[!htbp]",
             r"\caption{RQ3. Rank inside villages in a country that never trained: one Galileo-tiny vector, three "
             r"targets. 95\,\% intervals from 2,000 paired re-draws of villages. \have}",
             r"\label{tab:targets}", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lrrrll@{}}", r"\toprule",
             r"Data set & Tonnes (GL) & z-score (GLz) & Centred (GLc) & z-score $-$ tonnes & Centred $-$ tonnes \\",
             r"\midrule"]
    for data_set, name in NAMES.items():
        t, z, c = (ranks.loc[(data_set, arm), "rank_inside"] for arm in ["GL", "GLz", "GLc"])
        lines.append(f"{name} & {t:.3f} & {z:.3f} & {c:.3f} & {difference(fam.loc[(data_set, 'GLz')])} & "
                     f"{difference(fam.loc[(data_set, 'GLc')])} \\\\")
    z_minus, c_minus = pooled.loc["z - tonnes"], pooled.loc["c - tonnes"]
    lines += [r"\midrule",
              f"Mean of 9 & {pooled.loc['tonnes', 'mean']:.3f} & {pooled.loc['z', 'mean']:.3f} & "
              f"{pooled.loc['c', 'mean']:.3f} & \\textbf{{{z_minus['mean']:+.3f} [{z_minus.low:+.3f}, {z_minus.high:+.3f}]}} & "
              f"\\textbf{{{c_minus['mean']:+.3f} [{c_minus.low:+.3f}, {c_minus.high:+.3f}]}} \\\\",
              r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Bold = clear: after Holm over the 9 data sets, or the "
              r"interval of the mean of 9 above 0. Leave one country out (Burundi and Uganda always train), folds "
              r"1--4. Sources: pieces 31 and 32 of the team repository.}",
              r"\end{table*}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
