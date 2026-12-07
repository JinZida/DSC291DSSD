"""The RQ4 table of the appendix: per survey, the share of the weakest fifth that a visit to a fifth of the fields finds.

Reads results/41_visit_lists/ (recall.csv, paired.csv, all_visits.csv); fits nothing.
Writes report/generated/tab_weakest.tex.   Run from the repository folder:   python scripts/6_tables/65_make_rq4_table.py   (or: python run_all.py paper)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
RESULTS = ROOT / "results" / "41_visit_lists"
OUT = ROOT / "report" / "generated" / "tab_weakest.tex"
NAMES = {"kenya_oaf": "Kenya", "malawi_oaf_2020": "Malawi 2020", "malawi_2022": "Malawi 2022",
         "malawi_2023": "Malawi 2023", "zimbabwe_2024": "Zimbabwe 2024", "zimbabwe_lacuna": "Zimbabwe Lacuna",
         "tanzania_oaf": "Tanzania", "zambia_oaf": "Zambia", "rwanda_oaf": "Rwanda", "pooled": "Mean of 9"}


def main():
    recall = pd.read_csv(RESULTS / "recall.csv").set_index(["data_set", "list"])
    paired = pd.read_csv(RESULTS / "paired.csv").set_index(["data_set", "a", "b"])
    slots = pd.read_csv(RESULTS / "all_visits.csv").set_index("list")
    lines = [r"% Built by scripts/6_tables/65_make_rq4_table.py from results/41_visit_lists.",
             r"\begin{table}[H]",
             r"\caption{Simulated recall of the weakest fifth of fields, in percent. Each village-season with at "
             r"least five surveyed fields supplies one list. The last column gives the centred gain over chance in "
             r"percentage points, with 95\,\% intervals from 2,000 paired village resamples.}",
             r"\label{tab:weakest}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}lrrrrrl@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Held-out country} & Local & Centred $-$ chance, \\", r"\cmidrule(lr){4-5}",
             r"Survey & Lists & Chance & Tonnes & Centred & folds & held-out country \\", r"\midrule"]
    for data_set, name in NAMES.items():
        r = recall.loc[data_set, "recall"] * 100
        gain = paired.loc[(data_set, "Sc abroad", "chance")]
        clear = gain.low > 0 if data_set == "pooled" else gain.p_holm < 0.05
        text = f"{100 * gain.difference:+.1f} [{100 * gain.low:+.1f}, {100 * gain.high:+.1f}]".replace("-", "$-$")
        if data_set == "pooled":
            lines.append(r"\midrule")
        count = "---" if data_set == "pooled" else f"{recall.loc[(data_set, 'chance'), 'lists']:,}"
        lines.append(f"{name} & {count} & {r['chance']:.1f} & "
                     f"{r['S abroad']:.1f} & {r['Sc abroad']:.1f} & {r['Sc home']:.1f} & "
                     + (rf"\textbf{{{text}}}" if clear else text) + r" \\")
    r = slots.recall * 100
    gain = f"{r['Sc abroad'] - r['chance']:+.1f}".replace("-", "$-$")
    lines.append(f"All visits & {slots.loc['chance', 'lists']:,} & {r['chance']:.1f} & "
                 f"{r['S abroad']:.1f} & {r['Sc abroad']:.1f} & {r['Sc home']:.1f} & {gain}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\linewidth}{\scriptsize Local spatial folds use the centred stack. "
              r"Bold survey differences pass Holm correction across nine surveys. The mean weights each survey "
              r"equally and is bold if its interval excludes zero. The descriptive final row weights each of the "
              + f"{slots.loc['chance', 'visits']:,}" + r" visit slots equally.}", r"\end{table}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[10:-4]))


if __name__ == "__main__":
    main()
