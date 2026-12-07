"""41  Visit lists (RQ4): in a country with no local labels, a worker visits the fifth of each village's fields that
the satellite list ranks lowest. What share of the village's weakest fifth does the visit reach?

No model is fitted here: the script reads the saved predictions of piece 31 (run "new").

A LIST is the fields of one village-season with 5 or more surveyed fields, ordered by a prediction, lowest first.
The worker visits a fifth of the fields (rounded half up, at least 1). The target is the same number of fields: the
weakest fifth by crop-cut yield.
    recall = weakest fields that are visited / all weakest fields       (a list in random order: about 20 %)
Fields with equal predictions (or equal yields) share their places evenly, so a list with no order finds exactly
chance. Ties are common: fields at the same GPS point get the same satellite input.

The lists come from the stack of the 8 linear heads of piece 31:
    S abroad    trained on tonnes, the country never trained (leave one country out)
    Sc abroad   trained on the village-centred yield, the country never trained
    Sc home     trained on the village-centred yield, spatially held-out fields of the same survey (folds 1-4)
All three lists order the same fields, so each test is paired. The three comparisons were chosen before this run,
after seeing a broader RQ4 analysis on a different fold assignment with overlapping fields (not pre-registered):
    Sc abroad - chance      does the list find more than chance?        per survey (Holm over 9) and pooled
    Sc abroad - S abroad    does the centred target help the list?
    Sc abroad - Sc home     does the list lose in a new country?
Intervals: 2,000 re-draws of whole villages, seed [SEED, alphabetical place of the data set]. Pooled = the mean over
the nine data sets in each re-draw.
An additional descriptive estimate in all_visits.csv combines the nine surveys with one vote per visit slot.
It is the total number of hits (including fractional hits at ties) divided by the total number of visits.

Writes results/41_visit_lists/: recall.csv, paired.csv, all_visits.csv
Run from the repository folder:   python scripts/4_rq4_use/41_visit_lists.py      (about 1 minute)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield import data, scores, transfer

OUT = Path("results/41_visit_lists")
ALPHABET = sorted(data.SCORED)
SHARE = 0.2                # a fifth of the fields is visited, and the weakest fifth is the target
LIST_SIZE = 5              # a village-season of 5 or more surveyed fields has its own list
LISTS = ["S abroad", "Sc abroad", "Sc home"]
TESTS = [("Sc abroad", "chance"), ("Sc abroad", "S abroad"), ("Sc abroad", "Sc home")]


def read_lists(path="results/31_targets/predictions.parquet"):
    """One row per field of a list: data set, yield, village, village-season, and one column per list."""
    pred = transfer.read_predictions(path, filters=[("run", "==", "new"), ("arm", "in", ["S", "Sc"])])
    pred["list"] = pred.arm + pred.setting.map({"country": " abroad", "village": " home"})
    pred = pred[pred["list"].isin(LISTS)]
    lists = pred.pivot(index="field_season_id", columns="list", values="p")[LISTS]
    fields = pred[["field_season_id", "data_set", "y", "village", "cell"]].drop_duplicates().set_index("field_season_id")
    if not fields.index.is_unique:
        raise ValueError("The visit lists disagree on field outcomes or village-season identifiers")
    table = fields.loc[lists.index].join(lists)
    if table.isna().any().any() or not np.isfinite(table[[*LISTS, "y"]].to_numpy()).all():
        raise ValueError("Incomplete visit lists")                     # every field is in all three lists
    return table[scores.cell_size(table.cell.to_numpy()) >= LIST_SIZE]


def number_of(share, n):
    """How many fields a share of n fields is: rounded half up (not half to even), at least 1."""
    return max(1.0, float(np.floor(share * n + 0.5)))


def total_visits(part):
    """Sum the separately rounded visit quotas over eligible village-seasons."""
    return int(sum(number_of(SHARE, n) for n in part.groupby("cell").size() if n >= LIST_SIZE))


def all_visits(recall):
    """Descriptive recall over all visits, weighting each survey by its number of visit slots."""
    rows = []
    for name, part in recall[recall.data_set != "pooled"].groupby("list", sort=False):
        size = part[["fields", "lists", "visits"]].sum().to_dict()
        rows.append({"list": name, **size, "recall": np.average(part.recall, weights=part.visits)})
    return pd.DataFrame(rows)


def at_bottom(values, quota):
    """For each field, the share of it that lies among the `quota` lowest fields (1, 0, or a part at a tie).
    Fields with equal values share their places evenly."""
    _, code = np.unique(np.round(values, 9), return_inverse=True)       # equal values get the same number
    size = np.bincount(code)                                             # fields with each value
    below = np.cumsum(size) - size                                       # fields with a lower value
    return np.clip((quota - below) / size, 0.0, 1.0)[code]


def recall(part, seed, lists=LISTS):
    """Recall of the weakest fifth for each list and for chance: 1 + 2,000 values (value 0 = the data)."""
    names, village = np.unique(part.village.to_numpy(), return_inverse=True)
    counts = scores.village_draws(names, seed=seed)                      # counts[i, j] = village j in re-draw i
    hits = {name: np.zeros(len(names)) for name in [*lists, "chance"]}
    weakest = np.zeros(len(names))
    for rows in part.groupby("cell").indices.values():                   # one village-season
        n = number_of(SHARE, len(rows))                                  # visits = weakest fields = n
        truly = at_bottom(part.y.to_numpy()[rows], n)                    # 1 for a weakest field
        v = village[rows[0]]
        for name in lists:
            hits[name][v] += at_bottom(part[name].to_numpy()[rows], n) @ truly
        hits["chance"][v] += n * n / len(rows)                           # a random list: n visits, each weak n/m
        weakest[v] += n
    return {name: counts @ found / (counts @ weakest) for name, found in hits.items()}


def main(path="results/31_targets/predictions.parquet"):
    OUT.mkdir(parents=True, exist_ok=True)
    table = read_lists(path)
    assert sorted(table.data_set.unique()) == ALPHABET
    found = {d: recall(table[table.data_set == d], seed=[scores.SEED, ALPHABET.index(d)]) for d in data.SCORED}
    found["pooled"] = {name: np.mean([found[d][name] for d in data.SCORED], axis=0) for name in found[data.SCORED[0]]}

    rows, paired = [], []
    for d, values in found.items():
        part = table if d == "pooled" else table[table.data_set == d]
        quota = total_visits(part)
        for name, values_of_list in values.items():
            low, high = scores.interval(values_of_list)
            rows.append({"data_set": d, "list": name, "recall": values_of_list[0], "low": low, "high": high,
                         "fields": len(part), "lists": part.cell.nunique(), "visits": quota})
        for a, b in TESTS:
            difference = values[a] - values[b]
            low, high = scores.interval(difference)
            paired.append({"data_set": d, "a": a, "b": b, "difference": difference[0], "low": low, "high": high,
                           "p": scores.p_value(difference)})
    rows, paired = pd.DataFrame(rows), pd.DataFrame(paired)
    for _, index in paired[paired.data_set != "pooled"].groupby(["a", "b"]).groups.items():
        paired.loc[index, "p_holm"] = scores.holm(paired.loc[index, "p"].to_numpy(), len(data.SCORED))
    rows.to_csv(OUT / "recall.csv", index=False)
    paired.to_csv(OUT / "paired.csv", index=False)
    all_visits(rows).to_csv(OUT / "all_visits.csv", index=False)
    print(rows.pivot(index="data_set", columns="list", values="recall").round(3).to_string())
    print(paired.round(3).to_string())


if __name__ == "__main__":
    main()
