"""41  Visit lists (RQ4): with a fixed number of visits per village, what share of the lowest-yielding fields does
a satellite list find, at home and in a country with no local labels?

No model is fitted here: the script reads saved predictions.

A LIST is the fields of one village-season (5 or more fields), ordered by a model's prediction, lowest first.
A worker visits the share v of the fields of each village-season (v = 10 %, 20 %, ..., 50 %). The target is the
weakest fifth of the fields of each village-season (by the crop-cut yield).

    recall    = weakest fields that are visited / all weakest fields
    precision = weakest fields that are visited / all visits           (at v = 20 % the two are the same number)
    chance    = what a list in random order finds: recall v, precision 20 %

Equal predictions share their place evenly, so a list with no order finds exactly chance (visit_rules.py: rules and
functions). Intervals: 2,000 re-draws of whole villages, seed [SEED, alphabetical place of the data set]; all lists
of a data set share the draws, so differences are paired. Pooled = the mean over the nine data sets in each re-draw.

The lists:
    home    unseen villages of the own survey (village folds 1-4, 2 km gap)
        L1   place and year, no picture (the stack of rung L1)                          piece 14
        L2   + spectral features                                                         piece 14
        L4   + foundation models: the stack of the top rung                              piece 14
        GL GLz GLc   Galileo-tiny with a Ridge head on tonnes, z-score, village-centred  piece 31
    abroad  a country that never trained (leave one country out)
        GL GLz GLc   Galileo-tiny: tonnes, z-score, village-centred                      piece 31
        S  Sz  Sc    the stack of ten picture models: tonnes, z-score, village-centred   piece 36

Tests at v = 20 % (paired, pooled and per data set with Holm over 9): centred against tonnes (Galileo and stack),
the stack against Galileo, each list against chance, and at home the picture stacks against place and year.

Writes results/41_visit_lists/: curves.csv, paired.csv
Run from the repository folder:   python scripts/4_rq4_use/41_visit_lists.py      (about 10 minutes)
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield import data, scores

OUT = Path("results/41_visit_lists")
ALPHABET = sorted(data.SCORED)
LISTS = {"home": ["L1", "L2", "L4", "GL", "GLz", "GLc"], "abroad": ["GL", "GLz", "GLc", "S", "Sz", "Sc"]}
PAIRS = {"home": [("L2", "L1"), ("L4", "L1"), ("L4", "L2"), ("GLc", "GL"), ("L4", "GL")],
         "abroad": [("GLc", "GL"), ("GLz", "GL"), ("Sc", "S"), ("Sz", "S"), ("Sc", "GLc"), ("S", "GL")]}


def load_module(name, path):
    """Load a script as a module (its name starts with a number)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


visit_rules = load_module("visit_rules", "scripts/4_rq4_use/visit_rules.py")   # number_of, ties, at_bottom
VISITS, AT = visit_rules.VISITS, visit_rules.AT


def read_lists():
    """One table: setting (home / abroad), data set, list, field, yield, prediction, village, village-season."""
    keep = ["data_set", "field_season_id", "arm", "y", "p", "village", "cell"]
    ladder = pd.read_parquet("results/14_ladder/predictions.parquet")
    ladder = ladder[ladder.arm.isin(["L1", "L2", "L4"])][keep].assign(setting="home")
    heads = pd.read_parquet("results/31_targets/predictions.parquet")
    heads = heads[(heads.run == "new") & heads.arm.isin(["GL", "GLz", "GLc"])]
    heads = heads.assign(setting=heads.setting.map({"village": "home", "country": "abroad"}))[keep + ["setting"]]
    stack = pd.read_parquet("results/36_objective_everywhere/predictions.parquet")
    stack = stack[stack.arm.isin(["S", "Sz", "Sc"])][keep].assign(setting="abroad")
    return pd.concat([ladder, heads, stack], ignore_index=True)


def recall_and_precision(y, p, cells, villages, seed):
    """Recall, precision and their chance values for one list: each (5 visit shares, 1 + 2,000 re-draws).
    The same steps as found_inside of visit_rules.py, with the number of visits kept as well (for the precision)."""
    p = np.round(p, 9)
    in_draws = scores.cell_size(cells) >= scores.MIN_CELL            # the villages that the re-draws pick from
    names, code = np.unique(villages[in_draws], return_inverse=True)
    counts = scores.village_draws(names, seed=seed)                  # (re-draws, villages)
    village = np.full(len(y), -1)
    village[in_draws] = code
    shape = (len(VISITS), len(names))
    hits, by_chance, visits, weakest = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(len(names))
    listed = np.flatnonzero(scores.cell_size(cells) >= visit_rules.LIST_CELL)
    for members in pd.Series(np.arange(len(listed))).groupby(cells[listed]).indices.values():
        rows = listed[members]                                       # the fields of one village-season
        m, at, w = len(rows), village[rows[0]], np.ones(len(rows))
        n_weak = visit_rules.number_of(visit_rules.WEAK, m)
        n_visit = np.array([visit_rules.number_of(v, m) for v in VISITS])
        truly = visit_rules.at_bottom(*visit_rules.ties(y[rows]), w, [n_weak])[0]
        hits[:, at] += visit_rules.at_bottom(*visit_rules.ties(p[rows]), w, n_visit) @ truly
        by_chance[:, at] += n_weak * n_visit / m
        visits[:, at] += n_visit
        weakest[at] += n_weak
    all_weak, all_visits = counts @ weakest, visits @ counts.T
    return {"recall": hits @ counts.T / all_weak, "precision": hits @ counts.T / all_visits,
            "recall_chance": by_chance @ counts.T / all_weak, "precision_chance": by_chance @ counts.T / all_visits}


def summary(values):
    """Point value, 95 % interval and two-sided p of one series of re-draws (re-draw 0 = the data)."""
    low, high = scores.interval(values)
    return {"value": float(values[0]), "low": low, "high": high, "p": scores.p_value(values)}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lists = read_lists()
    found = {}                                        # (setting, data set, list) -> recall_and_precision
    for (setting, data_set), part in lists.groupby(["setting", "data_set"]):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        for name in LISTS[setting]:
            found[(setting, data_set, name)] = recall_and_precision(
                meta.y.to_numpy(), wide[name].to_numpy(), meta.cell.to_numpy(), meta.village.to_numpy(),
                seed=[scores.SEED, ALPHABET.index(data_set)])
        print(f"  {setting} {data_set}", flush=True)

    curves, paired = [], []
    for setting, names in LISTS.items():
        for name in names + ["chance"]:
            source = names[0] if name == "chance" else name          # chance is the same for every list
            keys = ("recall_chance", "precision_chance") if name == "chance" else ("recall", "precision")
            for j, visit in enumerate(VISITS):
                per_set = {d: found[(setting, d, source)] for d in data.SCORED}
                for data_set in data.SCORED + ["pooled"]:
                    line = {"setting": setting, "data_set": data_set, "list": name, "visit": visit}
                    for score, key in zip(("recall", "precision"), keys):
                        values = (np.mean([per_set[d][key][j] for d in data.SCORED], axis=0) if data_set == "pooled"
                                  else per_set[data_set][key][j])
                        s = summary(values)
                        line.update({score: s["value"], f"{score}_low": s["low"], f"{score}_high": s["high"]})
                    curves.append(line)
        pairs = PAIRS[setting] + [(name, "chance") for name in names]
        for a, b in pairs:
            differences = []
            for d in data.SCORED:
                other = found[(setting, d, names[0])]["recall_chance"] if b == "chance" else found[(setting, d, b)]["recall"]
                differences.append(found[(setting, d, a)]["recall"][AT] - other[AT])
                paired.append({"setting": setting, "data_set": d, "a": a, "b": b, **summary(differences[-1])})
            paired.append({"setting": setting, "data_set": "pooled", "a": a, "b": b,
                           **summary(np.mean(differences, axis=0))})
    curves, paired = pd.DataFrame(curves), pd.DataFrame(paired)
    for _, index in paired[paired.data_set != "pooled"].groupby(["setting", "a", "b"]).groups.items():
        paired.loc[index, "p_holm"] = scores.holm(paired.loc[index, "p"].to_numpy(), len(data.SCORED))
    curves.to_csv(OUT / "curves.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)

    at = curves[(curves.data_set == "pooled") & (curves.visit == visit_rules.WEAK)]
    print(at[["setting", "list", "recall", "recall_low", "recall_high"]].round(3).to_string())
    print(paired[paired.data_set == "pooled"].round(3).to_string())
