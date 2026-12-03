"""13  The scale of centring: does a head carry more order to a new country when it learns the yield
inside smaller groups?

RQ (the theory of the outside review): a head on tonnes learns a mix of the slope inside villages and
the slopes between villages, regions, data sets and countries. A head on (yield - a group mean) learns
only the slope inside that group. If the slope inside villages is the one that carries to a new
country, then the rank inside villages of a held-out country grows as the group gets smaller:
    tonnes < country ~ data set < region < region-season < 2 km box < village-season   (the order of the review).
In our data a 2 km box is SMALLER than a village-season (9,146 boxes, 3,624 village-seasons; variance.csv).
So the ladder is also read in the order of size: ... < region-season < village-season < 2 km box.

The targets (what a head learns). Each one is made from the train rows only:
    (no letter)  the yield in tonnes per hectare
    ct           the yield minus the mean of its country
    ds           the yield minus the mean of its data set (no scaling)
    z            the z-score inside each data set (as 06)
    rg           the yield minus the mean of its region (data set + column `region`, all seasons together)
    rs           the yield minus the mean of its region-season (data set + region + year + season)
    bx           the yield minus the mean of its 2 km box (06's boxes: data set, 2 km x 2 km, year, season)
    c            the yield minus the mean of its village-season (as 06)
  For ct ds rg rs bx c only the groups with 3 or more train fields train (06's rule for c), and the
  inputs are centred in the same groups (06 does this for c). Tonnes and z see the inputs as they are (as 06).
  Two side heads tell the two parts of a centred head apart:
    d0           as ds, but the inputs as they are     (d0 - z: the scaling; ds - d0: centring the inputs)
    c0           as c, but the inputs as they are      (c - c0: centring the inputs)
The inputs: A1, M, GL (as 06). Each head is a Ridge model; its penalty comes from the inner village folds.

The setting (06's country setting): hold out one country (KEN MWI ZWE TZA ZMB RWA); train on all
fields of the other countries (Burundi and Uganda always train); predict all fields of that country.

Steps:
    1. inputs:   A1, M, GL, as they are and centred in the groups of each level
    2. fit:      10 targets x 3 inputs = 30 heads, for each held-out country
    3. check:    tonnes, z and c must give the predictions and ranks of results/06_targets
    4. ranks:    the rank inside villages (cells of 3+ fields) of each head and data set, 2,000 village re-draws
    5. pairs:    each head against tonnes and against c, each step of the ladder (in both orders), the side
                 pairs; Holm over the 9 data sets
    6. pooled:   the mean over the 9 data sets (each data set with its own re-draws, as scores.pooled_effect)
    7. why:      alignment = the Pearson correlation inside villages of the predictions of two heads (how much
                 the learned order changes from one level to the next);
                 variance = how much of the spread of y and of the inputs each level takes away

Writes results/13_centring_scale/: predictions.parquet, reproduce.csv, ranks.csv, paired.csv, pooled.csv,
summary.csv, ladder.csv, alignment.csv, variance.csv
Run from the repository folder:   python experiments/13_centring_scale.py      (about 25 minutes, 4 processes)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, features, models, scores, splits

OUT = Path("results/13_centring_scale")
OLD = Path("results/06_targets")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train
PICTURES = ["A1", "M", "GL"]
LEVELS = {"ct": "country", "ds": "data set", "rg": "region", "rs": "region-season", "bx": "2 km box",
          "c": "village-season"}
TARGETS = ["", "ct", "ds", "z", "rg", "rs", "bx", "c", "d0", "c0"]
NAMES = {"": "tonnes", **LEVELS, "z": "z-score per data set", "d0": "data set, inputs as they are",
         "c0": "village-season, inputs as they are"}
LADDER = ["", "ct", "ds", "rg", "rs", "bx", "c"]            # the order of the review
BY_SIZE = ["", "ct", "ds", "rg", "rs", "c", "bx"]           # the order of size in our data (variance.csv)
ORDERS = {"ladder step": LADDER, "size step": BY_SIZE}
SIDE = [("d0", "z"), ("ds", "d0"), ("ds", "z"), ("c", "c0"), ("c", "z")]
FAMILY = len(data.SCORED)                                    # Holm over the 9 data sets


# ---------------------------------------------------------------- 1. inputs

def box_labels(df, km=2.0):
    """06's box: 2 km x 2 km (per data set, year and season) for each field (copied from 06_targets.py)."""
    labels = pd.Series(index=df.field_season_id.to_numpy(), dtype=object)
    for data_set, part in df.groupby("data_set"):
        east = part.longitude * 111.32 * np.cos(np.radians(part.latitude.mean()))
        north = part.latitude * 110.574
        labels.loc[part.field_season_id.to_numpy()] = (
            data_set + "|" + np.floor(east / km).astype(int).astype(str) + "|" + np.floor(north / km).astype(int)
            .astype(str) + "|" + part.season_year.astype(str) + "|" + part.season).to_numpy()
    return labels


def group_labels(df):
    """For each level, the group of each field. Every group lies inside one country."""
    season = df.season_year.astype(str) + "|" + df.season
    return {"ct": df.country_iso3.to_numpy(dtype=object),
            "ds": df.data_set.to_numpy(dtype=object),
            "rg": (df.data_set + "|" + df.region).to_numpy(dtype=object),
            "rs": (df.data_set + "|" + df.region + "|" + season).to_numpy(dtype=object),
            "bx": box_labels(df).loc[df.field_season_id].to_numpy(dtype=object),
            "c": df.cell.to_numpy(dtype=object)}


def centre_in_groups(X, group):
    """Each column minus its mean in the group (over the values that are there); an empty value stays
    empty; rounded to 9 decimals. The same sums as 06's centre_in_cells, so level c gives 06's numbers."""
    code, names = pd.factorize(group)
    there = np.isfinite(X)
    total, count = np.zeros((len(names), X.shape[1])), np.zeros((len(names), X.shape[1]))
    np.add.at(total, code, np.where(there, X, 0.0))
    np.add.at(count, code, there)
    with np.errstate(invalid="ignore"):
        return np.round(X - (total / count)[code], 9)


def picture_inputs(df, groups):
    """A1, M and GL, one row per field of df. Key (input, "") = as they are; (input, level) = centred in its groups."""
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    ids = df.field_season_id
    raw = {"A1": A1.reindex(ids).to_numpy(), "M": M.reindex(ids).to_numpy(), "GL": data.load_vectors("GL", ids)}
    inputs = {}
    for name, X in raw.items():
        inputs[name, ""] = X
        for level, group in groups.items():
            inputs[name, level] = centre_in_groups(X, group)
    return inputs


# ---------------------------------------------------------------- 2. fit

def make_targets(df, y, train, groups):
    """The 10 targets of one fit, from the yields of the train rows only.
    Gives {target: (the rows that train, the target of each row, the level the inputs are centred in)}."""
    tonnes = np.full(len(y), np.nan)
    tonnes[train] = y[train]
    z = np.full(len(y), np.nan)
    data_set = df.data_set.to_numpy()
    for name in np.unique(data_set[train]):                    # each data set on its own scale (as 06)
        rows = train[data_set[train] == name]
        z[rows] = (y[rows] - y[rows].mean()) / (y[rows].std() or 1.0)
    out = {"": (train, tonnes, ""), "z": (train, z, "")}
    for level, group in groups.items():
        large = train[scores.cell_size(group[train]) >= scores.MIN_CELL]     # groups with 3 or more train fields
        centred = np.full(len(y), np.nan)
        centred[large] = scores.centred(y[large], group[large])
        out[level] = (large, centred, level)
    out["d0"] = (out["ds"][0], out["ds"][1], "")              # the same target as ds, the inputs as they are
    out["c0"] = (out["c"][0], out["c"][1], "")
    return out


def fit_heads(df, y, inputs, groups, train, test):
    """Fit the 30 heads on the rows `train`; predict the rows `test`. Gives {arm: p}."""
    targets = make_targets(df, y, train, groups)
    preds = {}
    for name in PICTURES:
        for kind in TARGETS:
            rows, target, level = targets[kind]
            preds[name + kind] = models.ridge(inputs[name, level], target, rows, test, splits.inner_folds(df, rows))
    return preds


def country_setting(df, y, inputs, groups):
    """Hold out one country at a time: train on all fields of the other countries. One row per test field and head."""
    tables = []
    for country in HELD:
        train, test = splits.country_split(df, country)
        preds = fit_heads(df, y, inputs, groups, train, test)
        print(f"  {country} held out: {len(train):,} train, {len(test):,} test", flush=True)
        fields = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].reset_index(drop=True)
        for name in PICTURES:
            for kind in TARGETS:
                tables.append(fields.assign(fold=country, arm=name + kind, input=name, target=kind,
                                            y=y[test], p=preds[name + kind]))
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- 3. check against 06

def reproduce(pred, ranks):
    """Tonnes, z and c of this run against 06 (country setting): the largest gap in a prediction and in the rank."""
    arms = [name + kind for name in PICTURES for kind in ["", "z", "c"]]
    old_p = pd.read_parquet(OLD / "predictions.parquet", columns=["field_season_id", "setting", "run", "arm", "p"])
    old_p = old_p[(old_p.setting == "country") & (old_p.run == "new") & old_p.arm.isin(arms)]
    both = pred[pred.arm.isin(arms)].merge(old_p, on=["field_season_id", "arm"], suffixes=("", "_06"))
    p_gap = both.assign(gap=(both.p - both.p_06).abs()).groupby(["data_set", "arm"]).agg(
        fields_matched=("gap", "size"), largest_p_gap=("gap", "max")).reset_index()
    old = pd.read_csv(OLD / "ranks.csv")
    old = old[old.setting == "country"][["data_set", "arm", "rank_inside", "rank_inside_low", "rank_inside_high"]]
    table = ranks[ranks.arm.isin(arms)][["data_set", "arm", "n_fields", "rank_inside", "low", "high"]].merge(
        old, on=["data_set", "arm"], suffixes=("", "_06")).merge(p_gap, on=["data_set", "arm"])
    table["rank_gap"] = (table.rank_inside - table.rank_inside_06).abs()
    table["interval_gap"] = np.maximum((table.low - table.rank_inside_low).abs(),
                                       (table.high - table.rank_inside_high).abs())
    return table


# ---------------------------------------------------------------- 4-6. ranks, pairs, pooled

def rank_draws_one(part, seed):
    """The rank inside villages in 2,000 re-draws of villages, for each head of one data set: {arm: values}."""
    with threadpool_limits(1):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        W = scores.village_draws(meta.village.to_numpy(), seed=seed)
        return {arm: scores.rank_inside_in_draws(meta.y.to_numpy(), wide[arm].to_numpy(), meta.cell.to_numpy(), W)
                for arm in wide.columns}


def rank_draws(pred):
    """Two sets of re-draws, {(data set, arm): values} each, with the data sets in 4 processes side by side:
    for the tests per data set, seed SEED for each data set (as scores.rank_table and paired_rank);
    for the pooled mean, data set number i (in name order) gets the seed [SEED, i] (as scores.pooled_effect)."""
    names = sorted(pred.data_set.unique())                   # kenya_oaf, the largest, comes first
    jobs = [(name, pooled, [scores.SEED, index] if pooled else scores.SEED)
            for index, name in enumerate(names) for pooled in (False, True)]
    with ProcessPoolExecutor(max_workers=4) as workers:
        found = list(workers.map(rank_draws_one, [pred[pred.data_set == name] for name, _, _ in jobs],
                                 [seed for _, _, seed in jobs]))
    drawn, drawn_pooled = {}, {}
    for (name, pooled, seed), values in zip(jobs, found):
        (drawn_pooled if pooled else drawn).update({(name, arm): v for arm, v in values.items()})
    return drawn, drawn_pooled


def rank_lines(pred, drawn):
    """One line per data set and head: the rank inside villages and its 95 % interval."""
    lines = []
    for (data_set, arm), part in pred.groupby(["data_set", "arm"], sort=False):
        values = drawn[data_set, arm]
        low, high = scores.interval(values)
        lines.append({"data_set": data_set, "arm": arm, "input": part.input.iloc[0], "target": part.target.iloc[0],
                      "n_fields": len(part),
                      "n_in_large_cells": int((scores.cell_size(part.cell.to_numpy()) >= scores.MIN_CELL).sum()),
                      "rank_inside": float(values[0]), "low": low, "high": high})
    return pd.DataFrame(lines)


def all_pairs():
    """The pairs (family, input, a, b): the difference is a - b."""
    pairs = []
    for name in PICTURES:
        pairs += [("against tonnes", name, name + kind, name) for kind in TARGETS if kind != ""]
        pairs += [("against c", name, name + kind, name + "c") for kind in TARGETS if kind != "c"]
        for family, order in ORDERS.items():
            pairs += [(family, name, name + finer, name + coarser) for coarser, finer in zip(order, order[1:])]
        pairs += [("side", name, name + a, name + b) for a, b in SIDE]
    return pairs


def paired(drawn, pairs):
    """Head a minus head b on the same fields and re-draws, per data set. A head with no order counts as rank 0.
    p_holm = Holm over the 9 data sets of one pair."""
    lines = []
    for family, name, a, b in pairs:
        for data_set in data.SCORED:
            difference = np.nan_to_num(drawn[data_set, a], nan=0.0) - np.nan_to_num(drawn[data_set, b], nan=0.0)
            low, high = scores.interval(difference)
            lines.append({"family": family, "input": name, "a": a, "b": b, "data_set": data_set,
                          "rank_a": float(drawn[data_set, a][0]), "rank_b": float(drawn[data_set, b][0]),
                          "difference": float(difference[0]), "low": low, "high": high,
                          "p": scores.p_value(difference)})
    out = pd.DataFrame(lines)
    out["p_holm"] = out.groupby(["family", "a", "b"]).p.transform(lambda p: scores.holm(p, FAMILY))
    out["clear_win"] = (out.difference > 0) & (out.p_holm < 0.05)
    out["clear_loss"] = (out.difference < 0) & (out.p_holm < 0.05)
    return out


def pooled(drawn, pairs, arms):
    """The mean over the 9 data sets (equal weight) of each rank and of each difference, with a 95 % interval."""
    lines = []
    for arm in arms:
        values = np.mean([np.nan_to_num(drawn[data_set, arm], nan=0.0) for data_set in data.SCORED], axis=0)
        low, high = scores.interval(values)
        lines.append({"kind": "rank", "family": "", "a": arm, "b": "", "mean": float(values[0]), "low": low,
                      "high": high, "p": np.nan})
    for family, name, a, b in pairs:
        values = np.mean([np.nan_to_num(drawn[data_set, a], nan=0.0) - np.nan_to_num(drawn[data_set, b], nan=0.0)
                          for data_set in data.SCORED], axis=0)
        low, high = scores.interval(values)
        lines.append({"kind": "difference", "family": family, "a": a, "b": b, "mean": float(values[0]),
                      "low": low, "high": high, "p": scores.p_value(values)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 7. why

def alignment(pred):
    """Inside villages (cells of 3+ test fields): the Pearson correlation of the centred predictions of two heads
    of one input (1 = the same order and spacing; a step that changes the learned slope gives less than 1),
    and of each head with the centred yield (b = "y")."""
    lines = []
    for data_set, part in pred.groupby("data_set", sort=False):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        cells = meta.cell.to_numpy()
        big = scores.cell_size(cells) >= scores.MIN_CELL
        inside = {arm: scores.centred(wide[arm].to_numpy()[big], cells[big]) for arm in wide.columns}
        inside["y"] = scores.centred(meta.y.to_numpy()[big], cells[big])
        for name in PICTURES:
            arms = [name + kind for kind in TARGETS]
            for i, a in enumerate(arms):
                for b in ["y", *arms[i + 1:]]:
                    lines.append({"data_set": data_set, "input": name, "a": a, "b": b,
                                  "pearson": float(np.corrcoef(inside[a], inside[b])[0, 1])})
    return pd.DataFrame(lines)


def pearson_of(align, a, b):
    """The mean over the 9 data sets of the Pearson correlation inside villages of heads a and b."""
    rows = align[((align.a == a) & (align.b == b)) | ((align.a == b) & (align.b == a))]
    return float(rows.pearson.mean())


def share_left(values, total):
    """The sum of squares of the values over the sum of squares around the mean, per column (empty values left out)."""
    return np.nansum(values ** 2, axis=0) / total


def variance(df, inputs, groups):
    """The share of the spread that is left inside the groups of each level: of y, and of each input
    (the mean and the median over its columns). Over all open fields, and inside each data set
    (there only the levels below the data set)."""
    y = df.yield_t_ha.to_numpy()
    scopes = {"all open fields": np.ones(len(df), dtype=bool)}
    scopes.update({name: (df.data_set == name).to_numpy() for name in sorted(df.data_set.unique())})
    lines = []
    for scope, here in scopes.items():
        levels = LADDER if scope == "all open fields" else ["ds", "rg", "rs", "bx", "c"]
        for level in levels:
            y_left = y[here] - y[here].mean() if level == "" else scores.centred(y, groups[level])[here]
            group = np.zeros(int(here.sum())) if level == "" else groups[level][here]
            size = scores.cell_size(group)
            line = {"scope": scope, "level": NAMES[level], "fields": int(here.sum()), "groups": len(set(group)),
                    "median_fields_per_group": float(np.median(np.unique(pd.factorize(group)[0], return_counts=True)[1])),
                    "share_in_groups_of_3": float(np.mean(size >= scores.MIN_CELL)),
                    "y_share_left": float(share_left(y_left, np.sum((y[here] - y[here].mean()) ** 2)))}
            for name in PICTURES:
                X = inputs[name, ""][here]
                with np.errstate(invalid="ignore", divide="ignore"):
                    total = np.nansum((X - np.nanmean(X, axis=0)) ** 2, axis=0)
                    left = share_left(X - np.nanmean(X, axis=0) if level == "" else inputs[name, level][here], total)
                left = left[np.isfinite(left) & (total > 0)]
                line[f"{name}_share_left_mean"] = float(np.mean(left))
                line[f"{name}_share_left_median"] = float(np.median(left))
            lines.append(line)
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- tables for the reader

def summary(ranks, pairs, pool):
    """One line per head: its pooled rank, and against tonnes and against c (pooled and per data set)."""
    lines = []
    for name in PICTURES:
        for kind in TARGETS:
            arm = name + kind
            line = {"input": name, "target": kind, "arm": arm, "what": NAMES[kind],
                    "pooled_rank": pool[(pool.kind == "rank") & (pool.a == arm)]["mean"].iloc[0],
                    "median_rank": ranks[ranks.arm == arm].rank_inside.median()}
            for family, reference in [("against tonnes", name), ("against c", name + "c")]:
                if arm == reference:
                    continue
                short = "tonnes" if reference == name else "c"
                rows = pairs[(pairs.family == family) & (pairs.a == arm)]
                p = pool[(pool.kind == "difference") & (pool.family == family) & (pool.a == arm)].iloc[0]
                line.update({f"vs_{short}_pooled": p["mean"], f"vs_{short}_low": p.low, f"vs_{short}_high": p.high,
                             f"vs_{short}_p": p.p, f"vs_{short}_above": int((rows.difference > 0).sum()),
                             f"vs_{short}_clear_wins": int(rows.clear_win.sum()),
                             f"vs_{short}_clear_losses": int(rows.clear_loss.sum())})
            lines.append(line)
    table = pd.DataFrame(lines)
    first = ["input", "target", "arm", "what", "pooled_rank", "median_rank"]
    tonnes_first = [c for c in table.columns if c.startswith("vs_tonnes")] + [c for c in table.columns
                                                                               if c.startswith("vs_c_")]
    return table[first + tonnes_first]


def ladder(ranks, pairs, pool, align):
    """One line per order, input and step (a larger group -> the next smaller one): the pooled step with its
    interval, the data sets that go up, and how much the order inside villages changes (1 - mean Pearson)."""
    lines = []
    for family, order in ORDERS.items():
        for name in PICTURES:
            table = ranks[ranks.input == name].pivot(index="data_set", columns="target", values="rank_inside")[order]
            every_step_up = int((np.diff(table.to_numpy(), axis=1) > 0).all(axis=1).sum())
            for coarser, finer in zip(order, order[1:]):
                a, b = name + finer, name + coarser
                rows = pairs[(pairs.family == family) & (pairs.a == a) & (pairs.b == b)]
                p = pool[(pool.kind == "difference") & (pool.family == family) & (pool.a == a) & (pool.b == b)].iloc[0]
                lines.append({"order": family, "input": name, "from": NAMES[coarser], "to": NAMES[finer],
                              "pooled_rank_from": pool[(pool.kind == "rank") & (pool.a == b)]["mean"].iloc[0],
                              "pooled_rank_to": pool[(pool.kind == "rank") & (pool.a == a)]["mean"].iloc[0],
                              "pooled_step": p["mean"], "low": p.low, "high": p.high, "p": p.p,
                              "data_sets_up": int((rows.difference > 0).sum()), "clear_up": int(rows.clear_win.sum()),
                              "clear_down": int(rows.clear_loss.sum()),
                              "change_of_order": 1 - pearson_of(align, a, b),
                              "data_sets_with_every_step_up": every_step_up})
    return pd.DataFrame(lines)


def verdict(steps):
    """Print, per order and input: does the rank grow at every step (pooled, and per data set)?"""
    for (family, name), part in steps.groupby(["order", "input"], sort=False):
        largest_gain, largest_change = part.loc[part.pooled_step.idxmax()], part.loc[part.change_of_order.idxmax()]
        print(f"{family:11s} {name:2s}: pooled ranks " + " -> ".join(f"{r:.3f}" for r in
              [part.pooled_rank_from.iloc[0], *part.pooled_rank_to]) +
              f"; every pooled step up: {bool((part.pooled_step > 0).all())}; data sets with every step up: "
              f"{part.data_sets_with_every_step_up.iloc[0]} of 9; largest pooled gain {largest_gain['from']} -> "
              f"{largest_gain.to} ({largest_gain.pooled_step:+.3f}); largest change of order "
              f"{largest_change['from']} -> {largest_change.to} ({largest_change.change_of_order:.3f})")


if __name__ == "__main__":
    fields = data.load_fields()                        # all open fields: the country setting trains on all of them
    y = fields.yield_t_ha.to_numpy()
    groups = group_labels(fields)

    with threadpool_limits(4):
        inputs = picture_inputs(fields, groups)
        print("fit")
        pred = country_setting(fields, y, inputs, groups)
        print("score", flush=True)
        drawn, drawn_pooled = rank_draws(pred)

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    ranks = rank_lines(pred, drawn)
    ranks.to_csv(OUT / "ranks.csv", index=False)
    check = reproduce(pred, ranks)
    check.to_csv(OUT / "reproduce.csv", index=False)
    pairs = paired(drawn, all_pairs())
    pairs.to_csv(OUT / "paired.csv", index=False)
    arms = [name + kind for name in PICTURES for kind in TARGETS]
    pool = pooled(drawn_pooled, all_pairs(), arms)
    pool.to_csv(OUT / "pooled.csv", index=False)
    align = alignment(pred)
    align.to_csv(OUT / "alignment.csv", index=False)
    variance(fields, inputs, groups).to_csv(OUT / "variance.csv", index=False)
    summary(ranks, pairs, pool).to_csv(OUT / "summary.csv", index=False)
    steps = ladder(ranks, pairs, pool, align)
    steps.to_csv(OUT / "ladder.csv", index=False)

    print(f"check against 06: {len(check)} heads x data sets, largest prediction gap {check.largest_p_gap.max():.2e}, "
          f"largest rank gap {check.rank_gap.max():.2e}, largest interval gap {check.interval_gap.max():.2e}, "
          f"fields matched {int(check.fields_matched.sum()):,} of {int(check.n_fields.sum()):,}")
    if check.rank_gap.max() > 1e-9 or check.largest_p_gap.max() > 1e-9:
        print("WARNING: this run does not give the numbers of 06")
    verdict(steps)
    print(ranks.pivot(index="data_set", columns="arm", values="rank_inside")[arms].round(3).T.to_string())
