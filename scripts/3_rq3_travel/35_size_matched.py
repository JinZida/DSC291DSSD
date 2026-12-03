"""35  Size-matched transfer: does a head trained abroad on c order the fields of a village as well as a head
trained at home, when both learn from the same number of fields?

RQ (the hypothesis of an outside advisor, "the slope inside villages is the same in each country"): then a head
trained abroad on target c (the yield minus the mean of its village-season) orders the fields of a village as well
as a head trained at home, while a head on tonnes loses skill abroad (the slopes between villages and between
countries enter its weights). 06 found (rank inside villages, medians over the 9 data sets): GL 0.247 at home ->
0.199 abroad; GLc 0.236 -> 0.293; A1c 0.222 -> 0.237. But abroad trains on 1 to 160 times more fields than at home.
This piece takes the size away.

Words:
    local     piece 31's village setting: train inside the data set (the other village folds minus the 2 km gap),
              test = fold k (1..4)
    abroad    train on fields of the other countries only (Burundi and Uganda always in); test = all fields of
              the country. The other data sets of the same country (Malawi, Zimbabwe) are neither local nor abroad.
    heads     Ridge as in piece 31: A1 and GL on tonnes; A1c and GLc on c (only cells with 3 or more train fields train;
              the inputs are centred in their cells). Boosted trees (cropyield.models.trees and its settings) on A1:
              GB on tonnes, GBc on c (the inputs centred, as piece 31's NPGc), GBc0 on c with the inputs as they are.
    cell      a village-season. Every draw takes whole cells (only the last one can be cut), so a c head keeps
              its cells of 3+ fields.

Steps:
    0. check:    local 100 % and abroad all must give the predictions and the ranks of results/31_targets
    a. floor:    each raw A1 index as the prediction (no fit; higher = greener = more yield, the a priori sign)
    b. matched:  for each data set and fold k, a draw of foreign fields with as many fields as local trains on,
                 cell by cell: for each local cell (random order) an unused foreign cell of the nearest size; the
                 last cell is cut to the exact number. 20 draws. Also "both" = the local rows plus all foreign rows.
    c. curves:   abroad 500, 1,000, 2,000, 5,000 fields (random whole foreign cells) and all; local 25 %, 50 %
                 (random whole train cells) and 100 %; 20 draws each. The exchange rate: how many foreign fields
                 give the rank of one local field.
    d. trees:    GB, GBc, GBc0, local and abroad
    scores:      the rank inside villages over all test fields of a data set (cells of 3+), 2,000 re-draws of
                 villages. For the 20 matched draws: the mean rank over the draws in each re-draw. Paired tests,
                 Holm over the 9 data sets; pooled means over the 9 (each data set with its own re-draws).

Writes results/35_size_matched/: predictions.parquet, reproduce.csv, floor.csv, ranks.csv, draw_sizes.csv,
matched.csv, paired.csv, pooled.csv, curves.csv, exchange.csv, exchange_summary.csv, trees.csv
Run from the repository folder:   python scripts/3_rq3_travel/35_size_matched.py      (4 processes; about 40 minutes)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, features, models, scores, splits

OUT = Path("results/35_size_matched")
OLD = Path("results/31_targets")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train
PICTURES = ["A1", "GL"]
TARGETS = ["", "c"]
HEADS = ["A1", "A1c", "GL", "GLc"]
TREE_HEADS = ["GB", "GBc", "GBc0"]
DRAWS = 20                                                  # random draws of train fields
ABROAD_SIZES = [500, 1000, 2000, 5000]
LOCAL_SHARES = {"25%": 0.25, "50%": 0.5}
WORKERS = 4                                                 # 4 processes with 1 thread each
STATE = {}                                                  # what each process loads once


# ---------------------------------------------------------------- inputs (as in 31_targets.py)

def centre_in_cells(X, cell):
    """Each column minus its mean in the cell, rounded to 9 decimals (as in 31_targets.py)."""
    code, names = pd.factorize(cell)
    there = np.isfinite(X)
    total, count = np.zeros((len(names), X.shape[1])), np.zeros((len(names), X.shape[1]))
    np.add.at(total, code, np.where(there, X, 0.0))
    np.add.at(count, code, there)
    with np.errstate(invalid="ignore"):
        return np.round(X - (total / count)[code], 9)


def picture_inputs(df):
    """A1 and GL, one row per field of df: as they are, and centred in the cells (as in 31_targets.py)."""
    A1 = features.season_table(features.monthly_table(data.load_pictures()))
    inputs = {"A1": A1.reindex(df.field_season_id).to_numpy(), "GL": data.load_vectors("GL", df.field_season_id)}
    centred = {name: centre_in_cells(X, df.cell.to_numpy()) for name, X in inputs.items()}
    return inputs, centred


def start_worker():
    """Each process loads the fields and the inputs once and uses one thread."""
    STATE["limit"] = threadpool_limits(1)
    df = data.load_fields()
    inputs, centred = picture_inputs(df)
    STATE.update(df=df, y=df.yield_t_ha.to_numpy(), cell=df.cell.to_numpy(), inputs=inputs, centred=centred)


# ---------------------------------------------------------------- fits

def make_targets(df, y, train):
    """Tonnes and c of one fit, from the yields of the train rows only (as in 31_targets.py, without z)."""
    tonnes = np.full(len(y), np.nan)
    tonnes[train] = y[train]
    cell = df.cell.to_numpy()
    large = train[scores.cell_size(cell[train]) >= scores.MIN_CELL]    # cells with 3 or more train fields
    centred = np.full(len(y), np.nan)
    centred[large] = scores.centred(y[large], cell[large])
    return {"": (train, tonnes), "c": (large, centred)}


def ridge_heads(train, test):
    """The 4 Ridge heads, trained on the rows `train`, predicting the rows `test` (as piece 31's fit_all)."""
    df, y = STATE["df"], STATE["y"]
    targets = make_targets(df, y, train)
    preds = {}
    for name in PICTURES:
        for kind in TARGETS:
            rows, target = targets[kind]
            X = STATE["centred"][name] if kind == "c" else STATE["inputs"][name]
            preds[name + kind] = models.ridge(X, target, rows, test, splits.inner_folds(df, rows))
    return preds


def tree_heads(train, test):
    """GB (tonnes, A1 as is), GBc (c, A1 centred) and GBc0 (c, A1 as is): boosted trees with cropyield.models.trees."""
    y, X, Xc = STATE["y"], STATE["inputs"]["A1"], STATE["centred"]["A1"]
    rows, c = make_targets(STATE["df"], y, train)["c"]
    return {"GB": models.trees(X[train], y[train], X[test]),
            "GBc": models.trees(Xc[rows], c[rows], Xc[test]),
            "GBc0": models.trees(X[rows], c[rows], X[test])}


# ---------------------------------------------------------------- draws of train fields

def cells_of(rows):
    """The rows grouped by cell: a list of row arrays."""
    cell = STATE["cell"][rows]
    order = np.argsort(cell, kind="stable")
    starts = np.unique(cell[order], return_index=True)[1]
    return np.split(rows[order], starts[1:])


def cut(taken, want, rng):
    """Join the cells taken; the last one loses random rows, so that the draw has `want` rows."""
    surplus = sum(len(rows) for rows in taken) - want
    if surplus > 0:
        taken[-1] = rng.choice(taken[-1], len(taken[-1]) - surplus, replace=False)
    return np.sort(np.concatenate(taken))


def matched_draw(local, pool_cells, rng):
    """Foreign rows for one local train set: for each local cell (in random order) an unused foreign cell of the
    nearest size (ties at random), taken whole, until the draw has as many fields as `local`; the last cell is cut.
    When the local cells are used up first, random unused foreign cells fill the rest."""
    sizes = np.array([len(rows) for rows in pool_cells])
    used = np.zeros(len(sizes), dtype=bool)
    taken, have = [], 0
    for size in rng.permutation([len(rows) for rows in cells_of(local)]):
        if have >= len(local) or used.all():
            break
        free = np.flatnonzero(~used)
        gap = np.abs(sizes[free] - size)
        pick = rng.choice(free[gap == gap.min()])
        used[pick] = True
        taken.append(pool_cells[pick])
        have += sizes[pick]
    for pick in rng.permutation(np.flatnonzero(~used)):
        if have >= len(local):
            break
        taken.append(pool_cells[pick])
        have += sizes[pick]
    return cut(taken, len(local), rng)


def random_cells(pool_cells, size, rng):
    """Random whole cells of the pool until `size` fields; the last cell is cut."""
    taken, have = [], 0
    for pick in rng.permutation(len(pool_cells)):
        if have >= size:
            break
        taken.append(pool_cells[pick])
        have += len(pool_cells[pick])
    return cut(taken, size, rng)


def cell_share(train, share, rng):
    """A random share of the cells of the train rows, taken whole."""
    cells = cells_of(train)
    keep = rng.choice(len(cells), max(1, round(share * len(cells))), replace=False)
    return np.sort(np.concatenate([cells[i] for i in keep]))


def describe(rows):
    """The size of one train set: fields, cells, and fields in cells of 3+ (the rows that train a c head)."""
    cell = STATE["cell"][rows]
    return {"fields": len(rows), "cells": len(set(cell)),
            "fields_in_cells_of_3": int((scores.cell_size(cell) >= scores.MIN_CELL).sum())}


# ---------------------------------------------------------------- jobs (one process each)

def local_split(data_set, k):
    """Piece 31's village split inside one data set, and the foreign rows (the other countries)."""
    df = STATE["df"]
    here = (df.data_set == data_set).to_numpy()
    train, test = splits.village_split(df, k)
    country = df.country_iso3[here].iloc[0]
    return train[here[train]], test[here[test]], splits.country_split(df, country)[0]


def run_job(job):
    """One job: gives (test rows, {(source, size, draw, arm): predictions of the test rows}, sizes of the train sets)."""
    kind, where, what = job
    preds, sizes = {}, []
    if kind == "abroad":
        train, test = splits.country_split(STATE["df"], where)
        if what == "all":
            found = {**ridge_heads(train, test), **tree_heads(train, test)}
            preds.update({("abroad", "all", 0, arm): p for arm, p in found.items()})
            sizes.append({"part": "abroad", "where": where, "size": "all", "draw": 0, **describe(train)})
        else:
            rng = np.random.default_rng([models.SEED, 15, 3, HELD.index(where), what])
            pool_cells = cells_of(train)
            for draw in range(DRAWS):
                rows = random_cells(pool_cells, what, rng)
                preds.update({("abroad", str(what), draw, arm): p for arm, p in ridge_heads(rows, test).items()})
                sizes.append({"part": "abroad", "where": where, "size": str(what), "draw": draw, **describe(rows)})
        return test, preds, sizes
    train, test, foreign = local_split(where, what)
    if kind == "local":
        found = {**ridge_heads(train, test), **tree_heads(train, test)}
        preds.update({("local", "100%", 0, arm): p for arm, p in found.items()})
        both = np.sort(np.concatenate([train, foreign]))
        preds.update({("both", "all", 0, arm): p for arm, p in ridge_heads(both, test).items()})
        sizes += [{"part": "local", "where": where, "fold": what, "size": "100%", "draw": 0, **describe(train)},
                  {"part": "both", "where": where, "fold": what, "size": "all", "draw": 0, **describe(both)}]
    elif kind == "share":
        rng = np.random.default_rng([models.SEED, 15, 1, data.SCORED.index(where), what])
        for size, share in LOCAL_SHARES.items():
            for draw in range(DRAWS):
                rows = cell_share(train, share, rng)
                preds.update({("local", size, draw, arm): p for arm, p in ridge_heads(rows, test).items()})
                sizes.append({"part": "local", "where": where, "fold": what, "size": size, "draw": draw,
                              **describe(rows)})
    else:
        rng = np.random.default_rng([models.SEED, 15, 2, data.SCORED.index(where), what])
        pool_cells = cells_of(foreign)
        for draw in range(DRAWS):
            rows = matched_draw(train, pool_cells, rng)
            preds.update({("matched", "local n", draw, arm): p for arm, p in ridge_heads(rows, test).items()})
            sizes.append({"part": "matched", "where": where, "fold": what, "size": "local n", "draw": draw,
                          **describe(rows), **{"local_" + key: value for key, value in describe(train).items()}})
    return test, preds, sizes


def all_jobs(df):
    """Every job, in the order of a rough cost (the fields fitted), so that the slow ones start first."""
    country = df.drop_duplicates("data_set").set_index("data_set").country_iso3
    foreign = {name: int((df.country_iso3 != name).sum()) for name in HELD}
    cost = {}
    for name in HELD:
        cost["abroad", name, "all"] = 2 * foreign[name]
        cost.update({("abroad", name, size): DRAWS * size for size in ABROAD_SIZES})
    for data_set in data.SCORED:
        local = 0.75 * int((df.data_set == data_set).sum())
        for k in splits.OPEN_FOLDS:
            cost["matched", data_set, k] = DRAWS * local
            cost["share", data_set, k] = DRAWS * 0.75 * local
            cost["local", data_set, k] = local + foreign[country[data_set]]
    return sorted(cost, key=cost.get, reverse=True)


# ---------------------------------------------------------------- the rank inside villages in re-draws

def village_counts(villages, seed, draws=scores.DRAWS):
    """How often each village is in each re-draw (row 0: the data as it is), and the village of each row
    (as cropyield.scores.village_draws, without making the large table of rows)."""
    names, village_of_row = np.unique(np.asarray(villages), return_inverse=True)
    rng = np.random.default_rng(seed)
    times = np.ones((draws + 1, len(names)))
    for i in range(1, draws + 1):
        picked = rng.integers(0, len(names), len(names))
        times[i] = np.bincount(picked, minlength=len(names))
    return times, village_of_row


def tie_groups(values):
    """The order of the values, and (only when some values are equal) the first place of each group of equal
    values and the group of each place in that order."""
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    first = np.r_[True, ordered[1:] != ordered[:-1]]
    return order, (None if first.all() else (np.flatnonzero(first), np.cumsum(first) - 1))


def sorted_ranks(weight, groups):
    """The ranks in sorted order when the value at place j is repeated weight[d, j] times in re-draw d: the weight
    before it + (its weight + 1) / 2. Equal values share the mean rank of their group (as scipy's rankdata)."""
    if groups is None:
        return np.cumsum(weight, axis=1) - (weight - 1) / 2
    starts, group = groups
    total = np.add.reduceat(weight, starts, axis=1)
    return (np.cumsum(total, axis=1) - (total - 1) / 2)[:, group]


def ranks_in_draws(y, preds, cells, villages, seed, chunk=100):
    """The rank inside villages of each prediction in each re-draw of villages: {arm: values}. The same numbers
    as cropyield.scores.rank_inside_in_draws (step 0 checks this against piece 31), without repeating rows: the Pearson
    correlation of the ranks, each row weighted by how often its village is drawn."""
    times, village_of_row = village_counts(villages, seed)
    big = scores.cell_size(cells) >= scores.MIN_CELL
    y_order, y_groups = tie_groups(scores.centred(y[big], cells[big]))
    sides, out = {}, {}
    for arm, p in preds.items():
        values = scores.centred(p[big], cells[big])
        if np.isfinite(values).all():
            sides[arm], out[arm] = tie_groups(values), []
        else:
            out[arm] = [np.full(len(times), np.nan)]           # as scores.spearman: an empty value gives no rank
    for start in range(0, len(times), chunk):
        t = times[start:start + chunk][:, village_of_row[big]]
        middle = (t.sum(axis=1, keepdims=True) + 1) / 2         # the mean rank
        ra = np.empty(t.shape)
        ra[:, y_order] = sorted_ranks(t[:, y_order], y_groups) - middle
        spread_a = (t * ra ** 2).sum(axis=1)
        for arm, (order, groups) in sides.items():
            w = t[:, order]
            rb = sorted_ranks(w, groups) - middle
            with np.errstate(invalid="ignore", divide="ignore"):
                out[arm].append((w * ra[:, order] * rb).sum(axis=1) / np.sqrt(spread_a * (w * rb ** 2).sum(axis=1)))
    return {arm: np.concatenate(values) for arm, values in out.items()}


def draw_job(job):
    """One scoring job (one process): the re-draws of some predictions of one data set."""
    with threadpool_limits(1):
        return ranks_in_draws(*job)


# ---------------------------------------------------------------- a. the floor

def floor_predictions(df, A1):
    """Each raw A1 index as the prediction (higher = more yield: every index here grows with green leaf or leaf
    water), and the mean of the 10 after a z-score inside the data set (no yield is used).
    An empty value gets the mean of its cell (so it adds no order)."""
    table = pd.DataFrame(A1, columns=[f"{name}_{kind}" for name in features.INDICES for kind in ("max", "mean")])
    filled = table.fillna(table.groupby(df.cell.to_numpy()).transform("mean")).fillna(0.0)
    z = table.groupby(df.data_set.to_numpy()).transform(lambda column: (column - column.mean()) / column.std())
    z = z.fillna(z.groupby(df.cell.to_numpy()).transform("mean")).fillna(0.0)
    preds = {name: filled[name].to_numpy() for name in table.columns}
    preds["mean of 10"] = z.mean(axis=1).to_numpy()
    return preds, table.isna().sum()


def floor_points(df, floor):
    """The rank inside villages (no re-draw) of each floor prediction in each data set."""
    y, cells = df.yield_t_ha.to_numpy(), df.cell.to_numpy()
    lines = []
    for data_set in data.SCORED:
        rows = data_set_rows(df, data_set)
        lines += [{"data_set": data_set, "index": name, "rank_inside": scores.rank_inside(y[rows], p[rows], cells[rows])}
                  for name, p in floor.items()]
    return pd.DataFrame(lines)


def pick_abroad(points, df):
    """For each data set: the index with the best median rank over the scored data sets of the other countries."""
    country = df.drop_duplicates("data_set").set_index("data_set").country_iso3
    single = points[points["index"] != "mean of 10"]
    return {data_set: single[single.data_set.map(country) != country[data_set]].groupby("index").rank_inside
            .median().idxmax() for data_set in data.SCORED}


def floor_table(points, drawn, picks, missing):
    """a. One line per data set and index: its rank (the a priori sign) with its 95 % interval."""
    table = points.copy()
    ends = [scores.interval(drawn[data_set]["floor:" + name]) for data_set, name in zip(table.data_set, table["index"])]
    table["low"], table["high"] = [low for low, _ in ends], [high for _, high in ends]
    table["a_priori_sign_right"] = table.rank_inside > 0
    table["rank_with_the_best_sign"] = table.rank_inside.abs()      # the sign chosen on the test yields: no floor
    table["picked_abroad"] = table.data_set.map(picks) == table["index"]
    table["empty_values_in_all_open_fields"] = table["index"].map(missing).fillna(0).astype(int)
    return table


# ---------------------------------------------------------------- scores

def data_set_rows(df, data_set):
    """The rows of one data set in the order of the field id (as scores.rank_table)."""
    rows = np.flatnonzero((df.data_set == data_set).to_numpy())
    return rows[np.argsort(df.field_season_id.to_numpy()[rows], kind="stable")]


def tested_arms(P, floor, picks, data_set):
    """The predictions that enter a test, for one data set: {short name: full-length predictions}.
    "matched:X" stands for its 20 draws (they are scored one by one, then averaged in each re-draw)."""
    arms = {f"{source}:{arm}": P[source, size, 0, arm]
            for source, size in [("local", "100%"), ("abroad", "all"), ("both", "all")] for arm in HEADS}
    arms.update({f"{source}:{arm}": P[source, size, 0, arm] for source, size in [("local", "100%"), ("abroad", "all")]
                 for arm in TREE_HEADS})
    arms.update({f"matched{draw}:{arm}": P["matched", "local n", draw, arm] for draw in range(DRAWS) for arm in HEADS})
    arms.update({"floor:" + name: p for name, p in floor.items()})
    arms["floor:pick"] = floor[picks[data_set]]
    return arms


def draw_all(df, P, floor, picks, seed_of, group=16):
    """{data set: {arm: rank in each re-draw}} for the tested arms, in 4 processes (up to 16 arms in one job);
    the 20 matched draws are averaged in each re-draw."""
    jobs, owners = [], []
    for data_set in data.SCORED:
        rows = data_set_rows(df, data_set)
        arms = {arm: p[rows] for arm, p in tested_arms(P, floor, picks, data_set).items()}
        names = list(arms)
        for start in range(0, len(names), group):
            jobs.append((df.yield_t_ha.to_numpy()[rows], {arm: arms[arm] for arm in names[start:start + group]},
                         df.cell.to_numpy()[rows], df.village.to_numpy()[rows], seed_of(data_set)))
            owners.append(data_set)
    out = {data_set: {} for data_set in data.SCORED}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for data_set, found in zip(owners, pool.map(draw_job, jobs)):
            out[data_set].update(found)
    for drawn in out.values():
        for arm in HEADS:
            drawn[f"matched:{arm}"] = np.mean([np.nan_to_num(drawn.pop(f"matched{draw}:{arm}"), nan=0.0)
                                               for draw in range(DRAWS)], axis=0)
    return out


def contrasts():
    """The tests: (family, name, {arm: weight}); the difference is the weighted sum of the ranks."""
    tests = []
    for name in PICTURES:
        t, c = name, name + "c"
        for label, a, b in [("matched", "matched", "local"), ("abroad all", "abroad", "local")]:
            tests += [(label, f"{a} {c} - local {c}", {f"{a}:{c}": 1, f"local:{c}": -1}),
                      (label, f"{a} {t} - local {t}", {f"{a}:{t}": 1, f"local:{t}": -1}),
                      (label, f"({a} {c} - {a} {t}) - (local {c} - local {t})",
                       {f"{a}:{c}": 1, f"{a}:{t}": -1, f"local:{c}": -1, f"local:{t}": 1})]
        tests += [("target", f"matched {c} - matched {t}", {f"matched:{c}": 1, f"matched:{t}": -1}),
                  ("target", f"local {c} - local {t}", {f"local:{c}": 1, f"local:{t}": -1}),
                  ("target", f"abroad {c} - abroad {t}", {f"abroad:{c}": 1, f"abroad:{t}": -1}),
                  ("size", f"abroad {c} - matched {c}", {f"abroad:{c}": 1, f"matched:{c}": -1}),
                  ("size", f"abroad {t} - matched {t}", {f"abroad:{t}": 1, f"matched:{t}": -1}),
                  ("both", f"both {c} - local {c}", {f"both:{c}": 1, f"local:{c}": -1}),
                  ("both", f"both {c} - abroad {c}", {f"both:{c}": 1, f"abroad:{c}": -1}),
                  ("both", f"both {t} - local {t}", {f"both:{t}": 1, f"local:{t}": -1}),
                  ("both", f"(both {c} - both {t}) - (local {c} - local {t})",
                   {f"both:{c}": 1, f"both:{t}": -1, f"local:{c}": -1, f"local:{t}": 1})]
        for source in ["local", "abroad", "matched"]:
            for arm in [t, c]:
                tests.append(("floor", f"{source} {arm} - picked index", {f"{source}:{arm}": 1, "floor:pick": -1}))
    for source in ["local", "abroad"]:
        tests += [("trees", f"{source} GBc - {source} GB", {f"{source}:GBc": 1, f"{source}:GB": -1}),
                  ("trees", f"{source} GBc0 - {source} GBc", {f"{source}:GBc0": 1, f"{source}:GBc": -1}),
                  ("trees", f"{source} GBc - {source} A1c", {f"{source}:GBc": 1, f"{source}:A1c": -1}),
                  ("trees", f"{source} GB - {source} A1", {f"{source}:GB": 1, f"{source}:A1": -1})]
    tests += [("trees", "abroad GBc - local GBc", {"abroad:GBc": 1, "local:GBc": -1}),
              ("trees", "(abroad GBc - abroad GB) - (local GBc - local GB)",
               {"abroad:GBc": 1, "abroad:GB": -1, "local:GBc": -1, "local:GB": 1})]
    return tests


def difference(drawn, weights):
    """The weighted sum of the ranks in each re-draw (a head with no order counts as rank 0)."""
    return sum(weight * np.nan_to_num(drawn[arm], nan=0.0) for arm, weight in weights.items())


def paired(drawn):
    """Each test, per data set: the difference, its 95 % interval, its p; p_holm = Holm over the 9 data sets."""
    lines = []
    for family, name, weights in contrasts():
        for data_set in data.SCORED:
            values = difference(drawn[data_set], weights)
            low, high = scores.interval(values)
            lines.append({"family": family, "test": name, "data_set": data_set, "difference": float(values[0]),
                          "low": low, "high": high, "p": scores.p_value(values)})
    out = pd.DataFrame(lines)
    out["p_holm"] = out.groupby("test").p.transform(lambda p: scores.holm(p, len(data.SCORED)))
    out["clear_above"] = (out.difference > 0) & (out.p_holm < 0.05)
    out["clear_below"] = (out.difference < 0) & (out.p_holm < 0.05)
    return out


def pooled(drawn, pairs):
    """The mean over the 9 data sets (equal weight) of each tested rank and difference, with a 95 % interval;
    beside it the median over the 9 data sets and, for a difference, how many data sets lie above 0."""
    lines = []
    arms = [arm for arm in drawn[data.SCORED[0]] if not arm.startswith("floor:") or arm == "floor:pick"]
    for family, name, weights in [("rank", arm, {arm: 1}) for arm in arms] + contrasts():
        per_data_set = [difference(drawn[data_set], weights) for data_set in data.SCORED]
        values = np.mean(per_data_set, axis=0)
        low, high = scores.interval(values)
        line = {"family": family, "test": name, "mean": float(values[0]), "low": low, "high": high,
                "p": scores.p_value(values) if family != "rank" else np.nan,
                "median": float(np.median([v[0] for v in per_data_set]))}
        if family != "rank":
            rows = pairs[pairs.test == name]
            line.update({"data_sets_above_0": int((rows.difference > 0).sum()),
                         "clear_above": int(rows.clear_above.sum()), "clear_below": int(rows.clear_below.sum())})
        lines.append(line)
    return pd.DataFrame(lines)


def point_ranks(df, P):
    """The rank inside villages (no re-draw) of every prediction and data set: one line each."""
    y, cells = df.yield_t_ha.to_numpy(), df.cell.to_numpy()
    lines = []
    for data_set in data.SCORED:
        rows = data_set_rows(df, data_set)
        for (source, size, draw, arm), p in P.items():
            lines.append({"data_set": data_set, "source": source, "size": size, "draw": draw, "arm": arm,
                          "rank_inside": scores.rank_inside(y[rows], p[rows], cells[rows])})
    return pd.DataFrame(lines)


def rank_lines(points, drawn):
    """ranks.csv: the point rank of every prediction, and the interval of the ones with re-draws."""
    out = points.copy()
    single = out.draw.eq(0) & ~out.source.eq("matched") & out["size"].isin(["100%", "all"])
    out["low"], out["high"] = np.nan, np.nan
    for index in out.index[single]:
        line = out.loc[index]
        low, high = scores.interval(drawn[line.data_set][f"{line.source}:{line.arm}"])
        out.loc[index, ["low", "high"]] = [low, high]
    return out


# ---------------------------------------------------------------- step 0: the check against 06

def reproduce(df, P, drawn):
    """Local 100 % and abroad all against 06 (village and country settings): the largest gap in a prediction,
    in the rank and in the ends of its interval."""
    old_p = pd.read_parquet(OLD / "predictions.parquet", columns=["field_season_id", "setting", "run", "arm", "p"])
    old_p = old_p[(old_p.run == "new") & old_p.arm.isin(HEADS)]
    old_r = pd.read_csv(OLD / "ranks.csv")
    ids = pd.Series(np.arange(len(df)), index=df.field_season_id.to_numpy())
    lines = []
    for setting, source, size in [("village", "local", "100%"), ("country", "abroad", "all")]:
        for arm in HEADS:
            old = old_p[(old_p.setting == setting) & (old_p.arm == arm)]
            mine = P[source, size, 0, arm][ids.loc[old.field_season_id].to_numpy()]
            gap = pd.DataFrame({"data_set": df.data_set.to_numpy()[ids.loc[old.field_season_id].to_numpy()],
                                "gap": np.abs(mine - old.p.to_numpy())})
            for data_set in data.SCORED:
                values = drawn[data_set][f"{source}:{arm}"]
                low, high = scores.interval(values)
                ref = old_r[(old_r.setting == setting) & (old_r.data_set == data_set) & (old_r.arm == arm)].iloc[0]
                here = gap[gap.data_set == data_set].gap
                lines.append({"setting": setting, "data_set": data_set, "arm": arm, "fields_matched": len(here),
                              "fields_31": int(ref.n_fields), "largest_p_gap": here.max(),
                              "rank_inside": float(values[0]), "rank_inside_31": ref.rank_inside,
                              "rank_gap": abs(float(values[0]) - ref.rank_inside),
                              "interval_gap": max(abs(low - ref.rank_inside_low), abs(high - ref.rank_inside_high))})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- tables for the reader

def spread(values):
    """The median, the 10th and the 90th percentile of the ranks of the draws."""
    return {"median": float(np.median(values)), "p10": float(np.quantile(values, 0.1)),
            "p90": float(np.quantile(values, 0.9)), "mean": float(np.mean(values))}


def rank_of(here, source, size, arm):
    """The point ranks of one prediction (all its draws) in one data set."""
    return here[(here.source == source) & (here["size"] == size) & (here.arm == arm)].rank_inside.to_numpy()


def matched_table(points, sizes):
    """b. One line per data set and input: local, matched (20 draws), abroad all and both, tonnes (t) and c."""
    lines = []
    draws = sizes[sizes.part == "matched"]
    for data_set in data.SCORED:
        here = points[points.data_set == data_set]
        mine = draws[draws["where"] == data_set]
        for name in PICTURES:
            line = {"data_set": data_set, "input": name,
                    "local_fields": mine.groupby("fold").local_fields.first().mean(),
                    "matched_fields": mine.fields.mean(),
                    "local_fields_in_cells_of_3": mine.groupby("fold").local_fields_in_cells_of_3.first().mean(),
                    "matched_fields_in_cells_of_3": mine.fields_in_cells_of_3.mean()}
            for arm, key in [(name, "t"), (name + "c", "c")]:
                line[f"local_{key}"] = rank_of(here, "local", "100%", arm)[0]
                line.update({f"matched_{key}_{stat}": value
                             for stat, value in spread(rank_of(here, "matched", "local n", arm)).items()})
                line[f"abroad_all_{key}"] = rank_of(here, "abroad", "all", arm)[0]
                line[f"both_{key}"] = rank_of(here, "both", "all", arm)[0]
            lines.append(line)
    return pd.DataFrame(lines)


def curves_table(points, sizes, df):
    """c. One line per data set, head, side and size: the mean train fields (per fit) and the ranks over the draws."""
    country = df.drop_duplicates("data_set").set_index("data_set").country_iso3
    lines = []
    for data_set in data.SCORED:
        here = points[points.data_set == data_set]
        for arm in HEADS:
            for side, labels in [("abroad", [str(size) for size in ABROAD_SIZES] + ["all"]),
                                 ("local", list(LOCAL_SHARES) + ["100%"])]:
                where = country[data_set] if side == "abroad" else data_set
                for size in labels:
                    train = sizes[(sizes.part == side) & (sizes["where"] == where) & (sizes["size"] == size)]
                    ranks = rank_of(here, side, size, arm)
                    lines.append({"data_set": data_set, "arm": arm, "target": "c" if arm.endswith("c") else "tonnes",
                                  "side": side, "size": size, "draws": len(ranks), "train_fields": train.fields.mean(),
                                  "train_fields_in_cells_of_3": train.fields_in_cells_of_3.mean(), **spread(ranks)})
    return pd.DataFrame(lines)


def fields_needed(level, fields, ranks):
    """Where a curve (median ranks at increasing numbers of train fields) first reaches `level`: linear in
    log(fields) between two points. Gives (fields, sign): "=" found, "<=" the first point is already there,
    ">" the curve never gets there."""
    if ranks[0] >= level:
        return fields[0], "<="
    for i in range(1, len(fields)):
        if ranks[i] >= level:
            share = (level - ranks[i - 1]) / (ranks[i] - ranks[i - 1])
            return float(np.exp(np.log(fields[i - 1]) + share * (np.log(fields[i]) - np.log(fields[i - 1])))), "="
    return fields[-1], ">"


def exchange_table(curves):
    """The exchange rate for each data set and head: how many foreign fields give the median rank of the local
    head at 25 %, 50 % and 100 % (one local field = so many foreign fields); and, the other way, how many local
    fields give the rank of the head trained on all foreign fields."""
    lines = []
    for (data_set, arm), part in curves.groupby(["data_set", "arm"], sort=False):
        abroad = part[part.side == "abroad"].sort_values("train_fields")
        local = part[part.side == "local"].sort_values("train_fields")
        for _, point in local.iterrows():
            needed, sign = fields_needed(point["median"], abroad.train_fields.to_numpy(), abroad["median"].to_numpy())
            lines.append({"data_set": data_set, "arm": arm, "direction": "foreign fields for the local rank",
                          "at": "local " + point["size"], "level": point["median"],
                          "local_fields": point.train_fields, "foreign_fields": needed, "sign": sign,
                          "foreign_per_local_field": needed / point.train_fields})
        top = abroad[abroad["size"] == "all"].iloc[0]
        needed, sign = fields_needed(top["median"], local.train_fields.to_numpy(), local["median"].to_numpy())
        flip = {"<=": ">=", ">": "<", "=": "="}[sign]                # more local fields needed = a lower rate
        lines.append({"data_set": data_set, "arm": arm, "direction": "local fields for the rank of abroad all",
                      "at": "abroad all", "level": top["median"], "local_fields": needed,
                      "foreign_fields": top.train_fields, "sign": flip,
                      "foreign_per_local_field": top.train_fields / needed})
    return pd.DataFrame(lines)


def exchange_summary(exchange):
    """One line per head and local size: the median exchange rate over the 9 data sets. A curve that never gets
    there counts as an endless rate (so the median is a lower bound when such data sets exist)."""
    rows = exchange[exchange.direction == "foreign fields for the local rank"].copy()
    rows["rate"] = np.where(rows.sign == ">", np.inf, rows.foreign_per_local_field)
    return rows.groupby(["arm", "at"]).agg(median_rate=("rate", "median"), lowest=("rate", "min"),
                                           found=("sign", lambda s: int((s == "=").sum())),
                                           already_at_500=("sign", lambda s: int((s == "<=").sum())),
                                           never=("sign", lambda s: int((s == ">").sum()))).reset_index()


def trees_table(points):
    """d. One line per data set: the trees and the Ridge heads on A1, local and abroad."""
    lines = []
    for data_set in data.SCORED:
        here = points[(points.data_set == data_set) & points.source.isin(["local", "abroad"])
                      & points["size"].isin(["100%", "all"])]
        line = {"data_set": data_set}
        for source in ["local", "abroad"]:
            for arm in ["A1", "A1c", *TREE_HEADS]:
                line[f"{source}_{arm}"] = here[(here.source == source) & (here.arm == arm)].rank_inside.iloc[0]
        lines.append(line)
    return pd.DataFrame(lines)


def wide_predictions(df, P):
    """One row per field, one column per prediction ("source|size|draw|arm")."""
    table = df[["field_season_id", "data_set", "country_iso3", "village", "cell", "fold", "yield_t_ha"]].copy()
    columns = pd.DataFrame({"|".join(map(str, key)): p for key, p in P.items()}, index=table.index)
    return pd.concat([table, columns], axis=1)


def read_predictions(df):
    """The predictions of a finished fit, read back from predictions.parquet (the keys of fit())."""
    table = pd.read_parquet(OUT / "predictions.parquet")
    assert (table.field_season_id.to_numpy() == df.field_season_id.to_numpy()).all()
    P = {}
    for column in table.columns[7:]:
        source, size, draw, arm = column.split("|")
        P[source, size, int(draw), arm] = table[column].to_numpy()
    return P


# ---------------------------------------------------------------- the two parts of the run

def fit(df):
    """Every job in 4 processes: {(source, size, draw, arm): predictions of all rows}, and the train sizes."""
    P, sizes = {}, []
    jobs = all_jobs(df)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_worker) as pool:
        for i, (job, (test, preds, found)) in enumerate(zip(jobs, pool.map(run_job, jobs))):
            for key, p in preds.items():
                P.setdefault(key, np.full(len(df), np.nan))[test] = p
            sizes += found
            print(f"  {i + 1}/{len(jobs)} {job}", flush=True)
    return P, pd.DataFrame(sizes)


def score(fields, P, sizes):
    """Every score and table of this piece, written to OUT."""
    A1 = features.season_table(features.monthly_table(data.load_pictures())).reindex(fields.field_season_id)
    floor, missing = floor_predictions(fields, A1.to_numpy())
    floor_ranks = floor_points(fields, floor)
    picks = pick_abroad(floor_ranks, fields)
    drawn = draw_all(fields, P, floor, picks, lambda data_set: scores.SEED)
    print("  re-draws for the tests done", flush=True)
    names = sorted(data.SCORED)
    drawn_pooled = draw_all(fields, P, floor, picks, lambda data_set: [scores.SEED, names.index(data_set)])
    print("  re-draws for the pooled means done", flush=True)
    points = point_ranks(fields, P)

    check = reproduce(fields, P, drawn)
    check.to_csv(OUT / "reproduce.csv", index=False)
    floor_table(floor_ranks, drawn, picks, missing).to_csv(OUT / "floor.csv", index=False)
    rank_lines(points, drawn).to_csv(OUT / "ranks.csv", index=False)
    matched = matched_table(points, sizes)
    matched.to_csv(OUT / "matched.csv", index=False)
    pairs = paired(drawn)
    pairs.to_csv(OUT / "paired.csv", index=False)
    pool = pooled(drawn_pooled, pairs)
    pool.to_csv(OUT / "pooled.csv", index=False)
    curves = curves_table(points, sizes, fields)
    curves.to_csv(OUT / "curves.csv", index=False)
    exchange = exchange_table(curves)
    exchange.to_csv(OUT / "exchange.csv", index=False)
    rates = exchange_summary(exchange)
    rates.to_csv(OUT / "exchange_summary.csv", index=False)
    trees_table(points).to_csv(OUT / "trees.csv", index=False)

    print(f"check against piece 31: largest prediction gap {check.largest_p_gap.max():.2e}, largest rank gap "
          f"{check.rank_gap.max():.2e}, largest interval gap {check.interval_gap.max():.2e}, fields matched "
          f"{int(check.fields_matched.sum()):,} of {int(check.fields_31.sum()):,}")
    if max(check.largest_p_gap.max(), check.rank_gap.max(), check.interval_gap.max()) > 1e-9:
        print("WARNING: this run does not give the numbers of piece 31")
    pd.set_option("display.width", 250)
    print(matched.round(3).to_string())
    print(pool[pool.family != "rank"][["family", "test", "mean", "low", "high", "median", "data_sets_above_0",
                                       "clear_above", "clear_below"]].round(3).to_string())
    print(curves.pivot_table(index=["arm", "side", "size"], values="median", aggfunc="median").round(3).to_string())
    print(rates.round(2).to_string())


if __name__ == "__main__":
    fields = data.load_fields()                       # open rows only (fold 0 and its 2 km ring are not in them)
    OUT.mkdir(parents=True, exist_ok=True)
    print("fit", flush=True)
    P, sizes = fit(fields)
    wide_predictions(fields, P).to_parquet(OUT / "predictions.parquet", index=False)    # kept before the scores
    sizes.to_csv(OUT / "draw_sizes.csv", index=False)
    print("score", flush=True)
    score(fields, P, sizes)
