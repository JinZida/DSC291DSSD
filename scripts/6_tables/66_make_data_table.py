"""The data table of Section 3: the eleven data sets, their crop cuts, season windows and field counts.

Reads results/05_data/dataset_counts.csv (piece 05: counts, harvest years, open fields per season) and the season
windows of scripts/0_data/sentinel2_download/seasons.py; fits nothing. Source, crop-cut design and location type are
written below by hand, from the build code of the data file (scripts/0_data/sentinel2_download/survey.py: the
n_cuts and cut_area_m2 of each provider; Kenya: 40 m2 in 2016-17, 36 m2 in 2018-19, none recorded for 2020).
Writes report/generated/tab_data.tex.   Run from the repository folder:   python scripts/6_tables/66_make_data_table.py
(or: python run_all.py paper)
"""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]            # the repository folder
COUNTS = ROOT / "results" / "05_data" / "dataset_counts.csv"
OUT = ROOT / "report" / "generated" / "tab_data.tex"
MISS = r"\miss"
# data set: (name, source, crop cuts, location); the order of the table, in three blocks
ROWS = {
    "kenya_oaf": ("Kenya", "One Acre Fund", r"2 of 40 or 36 m$^2$\,$^a$", "point"),
    "malawi_oaf_2020": ("Malawi 2020", "One Acre Fund", f"mean of 2; area {MISS}", "point"),
    "malawi_2022": ("Malawi 2022", "FAO / NASA Harvest", r"2 of 25 m$^2$", "polygon"),
    "malawi_2023": ("Malawi 2023", "FAO / NASA Harvest", r"1 of 100 m$^2$", "polygon"),
    "zimbabwe_2024": ("Zimbabwe 2024", "PULA (Irgau et al.)", r"2 of 40 m$^2$", "point"),
    "zimbabwe_lacuna": ("Zimbabwe Lacuna", "PULA / Lacuna", r"1 of 40 m$^2$", "point"),
    "tanzania_oaf": ("Tanzania", "One Acre Fund", f"mean of 2; area {MISS}", "point"),
    "zambia_oaf": ("Zambia", "One Acre Fund", f"mean of 2; area {MISS}", "point"),
    "rwanda_oaf": ("Rwanda", "One Acre Fund", f"mean of 2; area {MISS}", "point"),
    "burundi_oaf": ("Burundi", "One Acre Fund", f"mean of 2; area {MISS}", "point"),
    "uganda_oaf": ("Uganda", "One Acre Fund", f"mean of 2; area {MISS}", "point"),
}
BLOCK_ENDS = {"zimbabwe_lacuna", "rwanda_oaf"}        # a rule after these rows
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_seasons():
    spec = importlib.util.spec_from_file_location("seasons", ROOT / "scripts" / "0_data" / "sentinel2_download" /
                                                  "seasons.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def years_text(text):
    """'2016 2017 2018' -> '2016--2018' (three or more years in a row); else '2022, 2023'."""
    years = [int(year) for year in str(text).split()]
    if len(years) >= 3 and years == list(range(years[0], years[-1] + 1)):
        return f"{years[0]}--{years[-1]}"
    return ", ".join(str(year) for year in years)


def window_text(seasons, country, season):
    first, n = seasons.WINDOWS[(country, season)]
    return f"{MONTHS[first - 1]}--{MONTHS[(first + n - 2) % 12]}"


def seasons_of(row):
    """{season: open fields}, from '...' like 'main 1570, masika 10'."""
    return {part.rsplit(" ", 1)[0]: int(part.rsplit(" ", 1)[1]) for part in row.open_by_season.split(", ")}


def main():
    seasons = load_seasons()
    counts = pd.read_csv(COUNTS).set_index("data_set")
    lines = [f"% Built by scripts/6_tables/66_make_data_table.py from results/05_data/dataset_counts.csv.",
             r"\begin{table*}[!htbp]",
             r"\caption{Eleven maize data sets in eight countries. Nine data sets in six countries get a score. "
             r"Burundi and Uganda only train.}",
             r"\label{tab:data}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}lllllp{2.1cm}rrrrl@{}}", r"\toprule",
             r"Data set & Source & Harvest & Crop cuts & Location & Season window & Kept & Locked & Usable & "
             r"Usable strict & Role \\", r"\midrule"]
    north = {}
    for data_set, (name, source, cuts, location) in ROWS.items():
        row = counts.loc[data_set]
        found = seasons_of(row)
        main_seasons = [s for s in found if s != "masika"]          # Arusha (masika) goes into the note
        if main_seasons == ["main"]:
            window = window_text(seasons, row.country, "main")
        else:
            window = ", ".join(f"{s} {window_text(seasons, row.country, s)}" for s in main_seasons)
        if "masika" in found:
            north[name] = (found["masika"], window_text(seasons, row.country, "masika"))
        role = r"\textbf{scored}" if row.role == "scored" else "train only"
        lines.append(f"{name} & {source} & {years_text(row.harvest_years)} & {cuts} & {location} & {window} & "
                     f"{row.kept:,} & {row.locked:,} & {row.open:,} & {row.open_strict:,} & {role} \\\\")
        if data_set in BLOCK_ENDS:
            lines.append(r"\midrule")
    scored = counts[counts.role == "scored"].open.sum()
    lines += [r"\midrule",
              rf"\textbf{{All}} &  &  &  &  &  & {counts.kept.sum():,} & {counts.locked.sum():,} & "
              rf"{counts.open.sum():,} &  & {scored:,} scored \\",
              r"\bottomrule", r"\end{tabular}"]
    notes = [f"{n_fields} usable {'field' if n_fields == 1 else 'fields'} of {name} (Arusha) use {window}"
             for name, (n_fields, window) in north.items()]
    lines += [r"\par\smallskip\parbox{\linewidth}{\scriptsize Kept = liberal set (intercropped fields are kept and "
              r"flagged). Locked = fold 0 and all fields within 2\,km of it. Usable = the open fields (folds 1--4). "
              r"Strict = not flagged as intercropped. " + "; ".join(notes) + r". $^a$ Kenya: boxes of 40\,m$^2$ in "
              r"2016--17 and of 36\,m$^2$ in 2018--19; the size of 2020 is not recorded.}",
              r"\end{table*}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
