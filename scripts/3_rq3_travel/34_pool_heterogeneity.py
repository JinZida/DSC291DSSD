"""34  Pool heterogeneity: does the gain of a centred target come from MIXING SURVEYS in the training pool, or from
the DISTANCE to the training fields?

Background (piece 31; old/docs/THEORY.md sections 3 and 5): a Ridge head on the yield minus its village-season mean (target c,
inputs centred in the cells) orders the fields of a village better than a head on tonnes in a country that never
trained (pooled over 9 data sets: +0.056 A1, +0.070 M, +0.068 GL), but not at home (about 0). The tonnes slope holds a
between-data-set cross-product S_D whenever the pool mixes surveys; centring removes it. An outside run claimed
"Curve B": with a constant multi-country pool the gain already appears on unseen villages at home, so it comes from
the heterogeneity of the pool, not from the distance. Here the test fields stay fixed and only the pool changes.

Test fields (the same for every pool): for data set d and village fold k = 1..4, the open fields of d in fold k
(piece 31's village split). Scores pool the 4 folds of d.
Five training pools for (d, k):
    P1  local survey             rows of d with fold != k, outside the frozen 2 km gap of fold k   (= 06, village)
    P2  local country            rows of every data set of d's country with fold != k, outside gap_k
    P3  many countries, full     P2 + all rows of every other country (all folds; Burundi and Uganda in)
    P4  many countries, matched  a random subset of P3 with exactly |P1| rows, seed [SEED, alphabetical place of d, k].
                                 It is drawn as whole cells in random order, the last cell cut to the exact size:
                                 a random subset of single rows would leave almost no cell of 3+ fields for the c head
                                 (P3 is 2 to 160 times larger than P1).
    P5  foreign only             all rows of every other country                                    (= 06, country)
P2 and P3 depend on the country and k only, P5 on the country only, so each is fitted once and predicts the test
fields of every data set of the country. In each pool: the 9 heads of piece 31 (A1, M, GL x tonnes, z, c) with piece 31's rules
(piece31.make_targets on the pool rows; the Ridge penalty on cropyield.splits.inner_folds of the pool rows; inputs from
piece31.picture_inputs).

Steps:
    0. check:      P1 must give piece 31's village predictions and P5 piece 31's country predictions (<= 1e-9), and their ranks
    1. fit:        5 pools x 9 heads; pools.csv says what each pool holds
    2. ranks:      the rank inside villages per (d, pool, head); 2,000 re-draws of villages with the seed [SEED,
                   alphabetical place of d], the same for every pool and head of d, so every comparison is paired
    3. paired:     gain       = rank(c) - rank(tonnes), rank(z) - rank(tonnes), each pool and input
                   delta_het  = gain(pool) - gain(P1), pools P2..P5 (the heterogeneity interaction; P4 size-matched)
                   gain_vs_P3 = gain(P4 or P5) - gain(P3): the size, and the local rows, at a fixed mix
                   pool_vs_P1 = rank(head, pool) - rank(head, P1): does pooling help a centred (or a tonnes) head?
                   per data set (Holm over 9) and pooled (the mean over the 9 data sets in each re-draw)
    4. mechanism:  per (d, pool, input):
                   between-survey share  trace(S_D) / trace(S) of the standardised X of the tonnes head (as
                                         cropyield.models.prepare makes it) in the pool; S_D = the cross-product of the
                                         data-set means; the mean over the 4 folds. 0 for a pool of one data set.
                   psi = 1 - cos_t(tonnes head, c head): cos_t = the correlation over d's test fields (cells of 3+)
                                         of the two heads' predictions after taking out each cell's mean (signed;
                                         label free; as piece 36)
                   Spearman over (d, pool, input) of delta_het (pools P2..P5) and of the gain (P1..P5) with the share
                   and with psi; permutation p (the driver shuffled inside each input / data set / both)

Writes results/34_pool_heterogeneity/: reproduce.csv, pools.csv, scores.csv, pooled.csv, paired.csv, mechanism.csv,
mechanism_test.csv, predictions.parquet
Run from the repository folder:   python scripts/3_rq3_travel/34_pool_heterogeneity.py      (4 processes, 1 thread each)
    python scripts/3_rq3_travel/34_pool_heterogeneity.py zambia_oaf some/folder      only these data sets, into another folder
    python scripts/3_rq3_travel/34_pool_heterogeneity.py all some/folder scores      the scores again, from the saved fits
"""
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from cropyield import data, models, scores, splits

OUT = Path("results/34_pool_heterogeneity")
OLD = Path("results/31_targets")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # the countries of the 9 scored data sets
POOLS = ["P1", "P2", "P3", "P4", "P5"]
POOL_NAMES = {"P1": "local survey", "P2": "local country", "P3": "many countries, full",
              "P4": "many countries, size-matched", "P5": "foreign only"}
INPUTS = ["A1", "M", "GL"]
TARGETS = ["", "z", "c"]
HEADS = [name + kind for name in INPUTS for kind in TARGETS]
ALPHABET = sorted(data.SCORED)                              # the alphabetical place of d sets its seeds
PERMUTATIONS = 10000
COUNTRY_POOLS = {"P2", "P3", "P5"}                          # pools that depend on the country, not on d
WORKERS = 4                                                 # 4 processes with 1 thread each
STATE = {}                                                  # what each process loads once


def load_module(name, path):
    """Load a script as a module (its name starts with a number)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


piece31 = load_module("piece31", "scripts/3_rq3_travel/31_targets.py")   # its input and target rules, as they are


# ---------------------------------------------------------------- 1. pools and fits

def outside_gap(fields, k, where):
    """The rows of `where` (True/False per row) with fold != k and outside the frozen 2 km gap of fold k."""
    return splits.rows(where & (fields.fold != k).to_numpy() & ~fields[f"gap_{k}"].to_numpy())


def cell_draw(cell, pool, size, seed):
    """A random subset of the rows `pool` with exactly `size` rows: whole cells in random order, the last one cut."""
    rng = np.random.default_rng(seed)
    code = pd.factorize(cell[pool])[0]
    order = np.argsort(code, kind="stable")
    members = np.split(pool[order], np.flatnonzero(np.diff(code[order])) + 1)
    taken, total = [], 0
    for j in rng.permutation(len(members)):
        taken.append(members[j])
        total += len(members[j])
        if total >= size:
            break
    if total > size:
        taken[-1] = rng.choice(taken[-1], len(taken[-1]) - (total - size), replace=False)
    return np.sort(np.concatenate(taken))


def fit_heads(fields, y, inputs, centred, train, test):
    """The 9 heads of piece 31 (as its fit_all), fitted on the rows `train`, predicting the rows `test`."""
    targets = piece31.make_targets(fields, y, train)
    preds = {}
    for name in INPUTS:
        for kind in TARGETS:
            rows, target = targets[kind]
            X = centred[name] if kind == "c" else inputs[name]
            preds[name + kind] = models.ridge(X, target, rows, test, splits.inner_folds(fields, rows))
    return preds


def between_share(Z, groups):
    """trace(S_D) / trace(S): the share of the sum of squares of the columns of Z (about their means) that lies
    between the groups (the data sets)."""
    Z = Z - Z.mean(axis=0)
    code = pd.factorize(groups)[0]
    sums = pd.DataFrame(Z).groupby(code).sum().to_numpy()          # one row per group, in the order of the codes
    return float(((sums ** 2).sum(axis=1) / np.bincount(code)).sum() / (Z ** 2).sum())


def describe(fields, y, inputs, train):
    """What a pool holds: its size, the rows its c head trains on, its data sets and countries, and the
    between-survey share of y and of each input (standardised as the tonnes head sees it)."""
    data_set = fields.data_set.to_numpy()[train]
    line = {"n_train": len(train),
            "n_c_rows": int((scores.cell_size(fields.cell.to_numpy()[train]) >= scores.MIN_CELL).sum()),
            "n_data_sets": len(set(data_set)), "n_countries": fields.country_iso3.iloc[train].nunique(),
            "share_y": between_share(y[train][:, None], data_set)}
    for name in INPUTS:
        Z = models.prepare(inputs[name][train], inputs[name][train[:1]])[0]
        line[f"share_{name}"] = between_share(Z, data_set)
    return line


def start_worker():
    """Each process loads the fields and the inputs once and uses one thread (on a busy machine, several OpenBLAS
    threads per process are slower than one)."""
    STATE["limit"] = threadpool_limits(1)
    fields = data.load_fields()
    inputs, centred = piece31.picture_inputs(fields)
    STATE.update(fields=fields, y=fields.yield_t_ha.to_numpy(), inputs=inputs, centred=centred,
                 points=splits.xyz(fields))


def pool_rows(pool, where, k):
    """The training rows of one pool. `where` = a country (P2, P3, P5) or a data set (P1, P4); k = the test fold."""
    fields = STATE["fields"]
    if pool == "P1":
        return outside_gap(fields, k, (fields.data_set == where).to_numpy())     # = piece 31's village split, inside d
    country = where if pool in COUNTRY_POOLS else fields.country_iso3[fields.data_set == where].iloc[0]
    in_country = (fields.country_iso3 == country).to_numpy()
    foreign = splits.rows(~in_country)                                        # = splits.country_split (piece 31)
    if pool == "P5":
        return foreign
    local = outside_gap(fields, k, in_country)
    if pool == "P2":
        return local
    mixed = np.union1d(local, foreign)
    if pool == "P3":
        return mixed
    size = len(pool_rows("P1", where, k))                                     # P4: as many rows as P1
    return cell_draw(fields.cell.to_numpy(), mixed, size, [models.SEED, ALPHABET.index(where), k])


def pool_line(d, k, pool, train, test, described):
    """One line of pools.csv: the pool of (d, k), its d-specific counts, and the test fields with a train row near."""
    fields, points = STATE["fields"], STATE["points"]
    here = (fields.data_set == d).to_numpy()
    country = (fields.country_iso3 == fields.country_iso3[here].iloc[0]).to_numpy()
    return {"data_set": d, "fold": k, "pool": pool, "name": POOL_NAMES[pool], "n_test": len(test), **described,
            "n_local_survey": int(here[train].sum()), "n_local_country": int(country[train].sum()),
            "n_foreign": int((~country[train]).sum()),
            "test_with_train_within_2km": int(splits.near(points[test], points[train], splits.GAP_KM).sum())}


def fit_job(pool, where, k, data_sets):
    """One pool: fit the 9 heads, predict its test fields (the fields of `where` among `data_sets`, in fold k; P5: in
    every fold). Gives (long tables, pool lines, minutes)."""
    started = time.time()
    fields, y = STATE["fields"], STATE["y"]
    column = fields.country_iso3 if pool in COUNTRY_POOLS else fields.data_set
    fold, data_set = fields.fold.to_numpy(), fields.data_set.to_numpy()
    scored = (column == where).to_numpy() & fields.data_set.isin(data_sets).to_numpy()
    test = splits.rows(scored if k is None else scored & (fold == k))
    train = pool_rows(pool, where, k)
    preds = fit_heads(fields, y, STATE["inputs"], STATE["centred"], train, test)
    described = describe(fields, y, STATE["inputs"], train)
    tables, lines = [], []
    for k_test in (splits.OPEN_FOLDS if k is None else [k]):
        in_k = fold[test] == k_test
        tables.append(piece31.long_table(fields, y, test[in_k], {arm: p[in_k] for arm, p in preds.items()}, pool,
                                         k_test))
        for d in sorted(set(data_set[test])):
            lines.append(pool_line(d, k_test, pool, train, test[in_k & (data_set[test] == d)], described))
    return tables, lines, (time.time() - started) / 60


def all_jobs(fields, data_sets):
    """Every fit: P5 per country, P2 and P3 per country and fold, P1 and P4 per data set and fold. Large ones first."""
    countries = [c for c in HELD if c in set(fields.country_iso3[fields.data_set.isin(data_sets)])]
    jobs = [("P5", country, None) for country in countries]
    jobs += [(pool, country, k) for country in countries for k in splits.OPEN_FOLDS for pool in ("P3", "P2")]
    jobs += [(pool, d, k) for d in data_sets for k in splits.OPEN_FOLDS for pool in ("P1", "P4")]
    return sorted(jobs, key=lambda job: (job[0] not in ("P5", "P3"), job[1] not in ("KEN", "kenya_oaf")))


def fit_all(fields, data_sets, started):
    """All jobs in 4 processes. Gives the long table of predictions and the table of pools."""
    tables, lines = [], []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_worker) as workers:
        futures = {workers.submit(fit_job, *job, data_sets): job for job in all_jobs(fields, data_sets)}
        for done, future in enumerate(as_completed(futures), 1):
            found_tables, found_lines, minutes = future.result()
            tables += found_tables
            lines += found_lines
            print(f"  {done}/{len(futures)} {futures[future]} {minutes:.1f} min (at {(time.time() - started) / 60:.1f})",
                  flush=True)
    pred = pd.concat(tables, ignore_index=True).rename(columns={"setting": "pool"})
    pred = pred.sort_values(["data_set", "pool", "arm", "field_season_id"]).reset_index(drop=True)
    pools = pd.DataFrame(lines).sort_values(["data_set", "fold", "pool"]).reset_index(drop=True)
    return pred, pools


# ---------------------------------------------------------------- 2. ranks in re-draws

def no_order_is_zero(values):
    """A re-draw with no order inside villages counts as rank 0 (as cropyield.scores.paired_rank)."""
    return np.nan_to_num(values, nan=0.0)


def drawn_ranks(values, T):
    """The average ranks (scipy's rankdata) of the rows when row j is repeated T[i, j] times, for each re-draw i at
    once: (draws, rows). Also the number of distinct values drawn in each re-draw."""
    order = np.argsort(values, kind="stable")
    start = np.flatnonzero(np.r_[True, np.diff(values[order]) != 0])     # the first place of each group of ties
    group = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(values)]))
    weight = np.add.reduceat(T[:, order], start, axis=1)                  # (draws, groups): how often each is drawn
    rank = np.cumsum(weight, axis=1) - weight + (weight + 1) / 2         # the mean place of a group of ties
    out = np.empty(T.shape)
    out[:, order] = rank[:, group]
    return out, (weight > 0).sum(axis=1)


def fast_rank_inside_in_draws(y, P, cells, W, chunk=200):
    """cropyield.scores.rank_inside_in_draws for many predictions at once (columns of P), without repeating rows: in each
    re-draw, the Spearman of the repeated rows = the Pearson of their average ranks, weighted by how often each row
    is drawn. y is ranked once for all heads. No value (nan) where one side has a single value, as scores.spearman."""
    big = scores.cell_size(cells) >= scores.MIN_CELL
    a = scores.centred(y[big], cells[big])
    B = [scores.centred(P[big, j], cells[big]) for j in range(P.shape[1])]
    out = np.full((W.shape[0], P.shape[1]), np.nan)
    for first in range(0, W.shape[0], chunk):
        T = W[first:first + chunk][:, big]
        n = T.sum(axis=1)
        rank_a, distinct_a = drawn_ranks(a, T)
        rank_a = rank_a - (T * rank_a).sum(axis=1, keepdims=True) / n[:, None]
        for j, b in enumerate(B):
            rank_b, distinct_b = drawn_ranks(b, T)
            rank_b = rank_b - (T * rank_b).sum(axis=1, keepdims=True) / n[:, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (T * rank_a * rank_b).sum(axis=1) / np.sqrt((T * rank_a ** 2).sum(axis=1) * (T * rank_b ** 2).sum(axis=1))
            out[first:first + chunk, j] = np.where((distinct_a > 1) & (distinct_b > 1), r, np.nan)
    return out


def rank_draws(part, check_draws=50):
    """For one data set: the rank inside villages of each (pool, head) in each re-draw (the same draws for all).
    The first `check_draws` re-draws are also scored with cropyield.scores.rank_inside_in_draws itself.
    Gives ({(pool, arm): ranks}, the wide table of predictions, the cells, the largest difference in that check)."""
    wide = part.pivot(index="field_season_id", columns=["pool", "arm"], values="p").sort_index()
    assert wide.notna().all().all(), "every pool must predict every test field"
    meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
    y, cells = meta.y.to_numpy(), meta.cell.to_numpy()
    W = scores.village_draws(meta.village.to_numpy(), seed=[scores.SEED, ALPHABET.index(part.data_set.iloc[0])])
    found = fast_rank_inside_in_draws(y, wide.to_numpy(), cells, W)
    drawn = {key: found[:, j] for j, key in enumerate(wide.columns)}
    gap = 0.0
    for key in wide.columns:
        slow = scores.rank_inside_in_draws(y, wide[key].to_numpy(), cells, W[:check_draws + 1])
        fast = drawn[key][:check_draws + 1]
        gap = np.inf if (np.isnan(slow) != np.isnan(fast)).any() else max(gap, float(np.nanmax(np.abs(slow - fast),
                                                                                              initial=0.0)))
    return drawn, wide, cells, gap


def start_scorer():
    """A scoring process uses one thread."""
    STATE["limit"] = threadpool_limits(1)


def score_job(part):
    """rank_draws of one data set, in a scoring process."""
    return part.data_set.iloc[0], rank_draws(part)


def score_all(pred, started):
    """rank_draws for each data set, in 4 processes. Gives {data set: (ranks, wide predictions, cells)} and
    {data set: the largest difference of the fast ranks to cropyield.scores.rank_inside_in_draws}."""
    found, gaps = {}, {}
    parts = sorted(pred.groupby("data_set"), key=lambda item: -len(item[1]))      # the largest first
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_scorer) as workers:
        for future in as_completed([workers.submit(score_job, part) for _, part in parts]):
            d, (drawn, wide, cells, gap) = future.result()
            found[d], gaps[d] = (drawn, wide, cells), gap
            print(f"  scored {d} (at {(time.time() - started) / 60:.1f} min)", flush=True)
    return dict(sorted(found.items())), gaps


# ---------------------------------------------------------------- 0. the check against piece 31

def reproduce(pred, found, gaps):
    """P1 against piece 31's village setting and P5 against piece 31's country setting (run new, the 9 heads):
    predictions on the same fields to 1e-9, and the rank inside villages of each data set. Also the fast ranks of
    the re-draws against cropyield.scores.rank_inside_in_draws (the first 50 re-draws of every pool and head)."""
    old = pd.read_parquet(OLD / "predictions.parquet", filters=[("run", "=", "new"), ("arm", "in", HEADS)])
    old = old[old.data_set.isin(set(pred.data_set))]
    ranks31 = pd.read_csv(OLD / "ranks.csv").set_index(["setting", "data_set", "arm"]).rank_inside
    lines = []
    for pool, setting in [("P1", "village"), ("P5", "country")]:
        theirs = old[old.setting == setting][["field_season_id", "data_set", "arm", "p"]]
        ours = pred[pred.pool == pool][["field_season_id", "data_set", "arm", "p"]]
        both = theirs.merge(ours, on=["field_season_id", "data_set", "arm"], how="outer", suffixes=("_31", ""))
        for (d, arm), part in both.groupby(["data_set", "arm"]):
            gap = (part.p - part.p_31).abs()
            ours_rank = float(found[d][0][(pool, arm)][0])
            lines.append({"pool": pool, "setting31": setting, "data_set": d, "arm": arm, "n": len(part),
                          "missing": int(part.p.isna().sum() + part.p_31.isna().sum()),
                          "max_abs_difference": float(gap.max()), "rank_ours": ours_rank,
                          "rank_31": float(ranks31.loc[(setting, d, arm)]),
                          "rank_abs_difference": abs(ours_rank - float(ranks31.loc[(setting, d, arm)]))})
    for d, gap in sorted(gaps.items()):
        lines.append({"pool": "all", "setting31": "fast ranks vs crop.scores, 50 re-draws", "data_set": d, "arm": "all",
                      "n": len(found[d][2]), "missing": 0, "max_abs_difference": gap, "rank_abs_difference": 0.0})
    table = pd.DataFrame(lines)
    table["match"] = (table.missing == 0) & (table.max_abs_difference <= 1e-9) & (table.rank_abs_difference <= 1e-9)
    return table


# ---------------------------------------------------------------- 3. tables

def head_parts(arm):
    """(input, target) of a head: 'GLc' -> ('GL', 'c'), 'GL' -> ('GL', 'tonnes')."""
    return (arm[:-1], arm[-1]) if arm[-1] in "zc" else (arm, "tonnes")


def score_lines(found, pools):
    """One line per data set, pool and head: the rank inside villages with its 95 % interval, and the pool sizes."""
    sizes = pools.groupby(["data_set", "pool"])[["n_train", "n_c_rows", "n_local_survey", "n_foreign"]].mean()
    lines = []
    for d, (drawn, _, cells) in sorted(found.items()):
        for (pool, arm), values in drawn.items():
            low, high = scores.interval(values)
            name, kind = head_parts(arm)
            lines.append({"data_set": d, "pool": pool, "arm": arm, "input": name, "target": kind,
                          "n_fields": len(cells), "n_in_large_cells": int((scores.cell_size(cells) >= scores.MIN_CELL).sum()),
                          "rank_inside": float(values[0]), "rank_inside_low": low, "rank_inside_high": high,
                          **{f"mean_{key}": value for key, value in sizes.loc[(d, pool)].items()}})
    return pd.DataFrame(lines)


def pooled_table(found):
    """The pooled rank inside villages (the mean over the data sets in each re-draw) of each pool and head."""
    lines = []
    for pool in POOLS:
        for arm in HEADS:
            mean = np.mean([no_order_is_zero(drawn[(pool, arm)]) for drawn, _, _ in found.values()], axis=0)
            low, high = scores.interval(mean)
            name, kind = head_parts(arm)
            lines.append({"pool": pool, "name": POOL_NAMES[pool], "arm": arm, "input": name, "target": kind,
                          "data_sets": len(found), "rank_inside": float(mean[0]), "low": low, "high": high})
    return pd.DataFrame(lines)


def comparisons():
    """Every paired quantity as a signed sum of ranks: (what, pool, input, target, [(sign, pool, arm), ...])."""
    out = []
    for name in INPUTS:
        for kind in ["c", "z"]:
            gain = lambda pool, sign=1: [(sign, pool, name + kind), (-sign, pool, name)]
            out += [("gain", pool, name, kind, gain(pool)) for pool in POOLS]
            out += [("delta_het", pool, name, kind, gain(pool) + gain("P1", -1)) for pool in POOLS[1:]]
            out += [("gain_vs_P3", pool, name, kind, gain(pool) + gain("P3", -1)) for pool in ["P4", "P5"]]
        for kind in TARGETS:
            out += [("pool_vs_P1", pool, name, kind or "tonnes", [(1, pool, name + kind), (-1, "P1", name + kind)])
                    for pool in POOLS[1:]]
    return out


def paired_table(found):
    """Each paired quantity per data set (95 % interval, p, Holm over 9) and pooled over the data sets."""
    lines = []
    for what, pool, name, kind, terms in comparisons():
        per_set, differences = [], []
        for d, (drawn, _, _) in sorted(found.items()):
            difference = sum(sign * no_order_is_zero(drawn[(p, arm)]) for sign, p, arm in terms)
            low, high = scores.interval(difference)
            per_set.append({"what": what, "pool": pool, "input": name, "target": kind, "data_set": d,
                            "difference": float(difference[0]), "low": low, "high": high,
                            "p": scores.p_value(difference)})
            differences.append(difference)
        for line, p in zip(per_set, scores.holm([line["p"] for line in per_set], len(data.SCORED))):
            line["p_holm"] = p
        pooled = np.mean(differences, axis=0)
        low, high = scores.interval(pooled)
        lines += per_set + [{"what": what, "pool": pool, "input": name, "target": kind, "data_set": "pooled",
                             "data_sets": len(differences), "difference": float(pooled[0]), "low": low,
                             "high": high, "p": scores.p_value(pooled),
                             "wins": sum(line["difference"] > 0 for line in per_set),
                             "holm_wins": sum(line["difference"] > 0 and line["p_holm"] < 0.05 for line in per_set),
                             "holm_losses": sum(line["difference"] < 0 and line["p_holm"] < 0.05 for line in per_set)}]
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 4. mechanism

def within_cosine(a, b, cells):
    """cos_t: the correlation of two predictions after taking out each cell's mean (cells of 3+ fields)."""
    big = scores.cell_size(cells) >= scores.MIN_CELL
    a, b = scores.centred(a[big], cells[big]), scores.centred(b[big], cells[big])
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def mechanism(found, pools):
    """Per (d, pool, input): the between-survey shares (mean over the folds), psi, the ranks, gains and delta_het."""
    share = pools.groupby(["data_set", "pool"])[["share_y"] + [f"share_{name}" for name in INPUTS]].mean()
    lines = []
    for d, (drawn, wide, cells) in sorted(found.items()):
        for name in INPUTS:
            for pool in POOLS:
                rank = {kind: float(no_order_is_zero(drawn[(pool, name + kind)][:1])[0]) for kind in TARGETS}
                p = {kind: wide[(pool, name + kind)].to_numpy() for kind in TARGETS}
                line = {"data_set": d, "pool": pool, "input": name,
                        "between_share_x": share.loc[(d, pool), f"share_{name}"],
                        "between_share_y": share.loc[(d, pool), "share_y"],
                        "psi_c": 1.0 - within_cosine(p[""], p["c"], cells),
                        "psi_z": 1.0 - within_cosine(p[""], p["z"], cells),
                        "rank_T": rank[""], "rank_z": rank["z"], "rank_c": rank["c"],
                        "gain_c": rank["c"] - rank[""], "gain_z": rank["z"] - rank[""]}
                base = line if pool == "P1" else base
                for kind in ["c", "z"]:
                    line[f"delta_het_{kind}"] = line[f"gain_{kind}"] - base[f"gain_{kind}"] if pool != "P1" else np.nan
                    line[f"dpsi_{kind}"] = line[f"psi_{kind}"] - base[f"psi_{kind}"] if pool != "P1" else np.nan
                lines.append(line)
    return pd.DataFrame(lines)


def permutation_spearman(x, y, groups, seed):
    """Spearman of x and y, and its permutation p (x shuffled inside each group): one-sided (above) and two-sided."""
    observed = scores.spearman(x, y)
    if not np.isfinite(observed):
        return {"spearman": observed, "p_above": np.nan, "p_two_sided": np.nan}
    rng = np.random.default_rng(seed)
    index = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    rank_x, rank_y = rankdata(x), rankdata(y) - rankdata(y).mean()     # ranking commutes with shuffling
    shuffled = np.tile(rank_x, (PERMUTATIONS, 1))
    for i in range(PERMUTATIONS):
        for rows in index:
            shuffled[i, rows] = rank_x[rng.permutation(rows)]
    shuffled -= shuffled.mean(axis=1, keepdims=True)
    drawn = shuffled @ rank_y / np.sqrt((shuffled ** 2).sum(axis=1) * (rank_y @ rank_y))   # Pearson of the ranks
    return {"spearman": observed, "p_above": (1 + np.sum(drawn >= observed - 1e-12)) / (1 + PERMUTATIONS),
            "p_two_sided": (1 + np.sum(np.abs(drawn) >= abs(observed) - 1e-12)) / (1 + PERMUTATIONS)}


def mechanism_tests(table):
    """Does delta_het (pools P2..P5) or the gain (P1..P5) grow with the between-survey share and with psi?
    Spearman over (d, pool, input); the driver is shuffled inside each input (main), each data set, or both."""
    tests = [("delta_het_{k}", "between_share_x", POOLS[1:]), ("delta_het_{k}", "dpsi_{k}", POOLS[1:]),
             ("gain_{k}", "between_share_x", POOLS), ("gain_{k}", "psi_{k}", POOLS)]
    groupings = {"input": ["input"], "data_set": ["data_set"], "data_set x input": ["data_set", "input"]}
    lines, i = [], 0
    for kind in ["c", "z"]:
        for outcome, driver, pools in tests:
            part = table[table.pool.isin(pools)]
            x, y = part[driver.format(k=kind)].to_numpy(dtype=float), part[outcome.format(k=kind)].to_numpy(dtype=float)
            for grouping, keys in groupings.items():
                groups = part[keys].astype(str).agg("|".join, axis=1).to_numpy()
                found = permutation_spearman(x, y, groups, [models.SEED, 22, i])
                i += 1
                lines.append({"target": kind, "outcome": outcome.format(k=kind), "driver": driver.format(k=kind),
                              "pools": "+".join(pools), "shuffled_inside": grouping, "points": len(part), **found})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- summary

def summary(check, pooled, paired, tests):
    """A compact print of the main numbers."""
    print(f"\n0. check against piece 31: {int(check.match.sum())} of {len(check)} match; largest prediction "
          f"difference {check.max_abs_difference.max():.2e}, largest rank difference {check.rank_abs_difference.max():.2e}")
    print("\npooled rank inside villages (mean over the data sets) [95 % interval]:")
    show = pooled.assign(cell=lambda t: t.rank_inside.map("{:.3f}".format) + " [" + t.low.map("{:.3f}".format) + ", "
                         + t.high.map("{:.3f}".format) + "]")
    print(show.pivot(index="arm", columns="pool", values="cell").reindex(HEADS).to_string())
    pooled_lines = paired[paired.data_set == "pooled"]
    for what in ["gain", "delta_het", "gain_vs_P3", "pool_vs_P1"]:
        print(f"\n{what}, pooled: difference [interval] p | wins | Holm wins / losses")
        for _, line in pooled_lines[pooled_lines.what == what].iterrows():
            print(f"  {line.pool} {line.input:>2} {line.target:<6} {line.difference:+.3f} [{line.low:+.3f}, "
                  f"{line.high:+.3f}] p {line.p:.4f} | {int(line.wins)}/{int(line.data_sets)} | "
                  f"{int(line.holm_wins)} / {int(line.holm_losses)}")
    print("\nmechanism (Spearman over (d, pool, input), permutation p):")
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else data.SCORED
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    scores_only = len(sys.argv) > 3 and sys.argv[3] == "scores"      # reuse the saved fits of `out`
    started = time.time()
    fields = data.load_fields()                             # open rows only (fold 0 and its 2 km ring are not in them)
    assert fields.fold.isin(splits.OPEN_FOLDS).all()
    out.mkdir(parents=True, exist_ok=True)

    if scores_only:
        pred, pools = pd.read_parquet(out / "predictions.parquet"), pd.read_csv(out / "pools.csv")
    else:
        print("fit", flush=True)
        pred, pools = fit_all(fields, data_sets, started)
        pred.to_parquet(out / "predictions.parquet", index=False)      # kept before the scores
        pools.to_csv(out / "pools.csv", index=False)

    print("score", flush=True)
    found, gaps = score_all(pred, started)
    with threadpool_limits(4):
        check = reproduce(pred, found, gaps)
        check.to_csv(out / "reproduce.csv", index=False)
        if not check.match.all():
            print("CHECK FAILED: P1 or P5 differs from piece 31", flush=True)
        score_lines(found, pools).to_csv(out / "scores.csv", index=False)
        pooled = pooled_table(found)
        pooled.to_csv(out / "pooled.csv", index=False)
        paired = paired_table(found)
        paired.to_csv(out / "paired.csv", index=False)
        table = mechanism(found, pools)
        table.to_csv(out / "mechanism.csv", index=False)
        tests = mechanism_tests(table)
        tests.to_csv(out / "mechanism_test.csv", index=False)
    summary(check, pooled, paired, tests)
    print(f"\nall done in {(time.time() - started) / 60:.1f} minutes", flush=True)
