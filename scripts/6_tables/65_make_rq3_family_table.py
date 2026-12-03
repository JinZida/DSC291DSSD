"""The small RQ3 table of model families: the gain of the centred objective over tonnes, abroad and at home.

Reads the saved results (pieces 33 and 37); fits nothing.
Writes report/generated/tab_family.tex.   Run from the repository folder:   python scripts/6_tables/65_make_rq3_family_table.py   (or: python run_all.py paper)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "generated" / "tab_family.tex"
# (label, piece, tonnes head, centred head)
ROWS = [("Ridge, centred inputs and target", "33_why_centring", "T", "C"),
        ("Boosted trees, centred inputs and target", "37_nonlinear_heads", "GBT", "GBC"),
        ("Boosted trees, within loss", "37_nonlinear_heads", "GBT", "GBFE"),
        ("Neural network, centred inputs and target", "37_nonlinear_heads", "NNT", "NNC"),
        ("Neural network, within loss", "37_nonlinear_heads", "NNT", "NNFE")]


def gain(row):
    """+0.068 [+0.047, +0.090], bold when the interval excludes zero."""
    text = f"{row.value:+.3f} [{row.low:+.3f}, {row.high:+.3f}]".replace("-", "$-$")
    return f"\\textbf{{{text}}}" if (row.low > 0 or row.high < 0) else text


def main():
    lines = [r"\begin{table}[H]",
             r"\caption{The centred objective across learners (Galileo embedding): rank inside villages in a held-out "
             r"country, and the paired gain over the head on tonnes abroad and at home.}",
             r"\label{tab:family}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}>{\RaggedRight}p{2.25cm}rrll@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Rank abroad} & \multicolumn{2}{c}{Gain of the centred objective} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Head & tonnes & centred & abroad & at home \\", r"\midrule"]
    for label, piece, tonnes, centred in ROWS:
        pooled = pd.read_csv(RESULTS / piece / "pooled.csv").set_index(["setting", "arm"]).value
        paired = pd.read_csv(RESULTS / piece / "paired.csv")
        paired = paired[(paired.data_set == "pooled") & (paired.a == centred) & (paired.b == tonnes)].set_index("setting")
        lines.append(f"{label} & {pooled[('country', tonnes)]:.3f} & {pooled[('country', centred)]:.3f} & "
                     f"{gain(paired.loc['country'])} & {gain(paired.loc['village'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Mean of nine surveys; 95\,\% intervals from 2,000 paired "
              r"re-draws of villages; bold = the interval excludes zero. Trees and networks abroad: the regularisation "
              r"level chosen on inner folds; at home: the middle level.}",
              r"\end{table}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
