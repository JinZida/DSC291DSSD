"""36  The objective everywhere: does a target about the order inside villages help every picture learner abroad?

RQ3 (old/docs/THEORY.md sections 4-5 and open test 2): in a country that never trained, a Ridge head on the yield
minus its village-season mean (target c) orders the fields of a village better than a head on tonnes (piece 31,
pooled over 9 data sets: A1 0.229 / M 0.173 / GL 0.253 against 0.173 / 0.103 / 0.185). Does this hold for every
picture learner (each stored foundation-model vector, boosted trees, the stack of all of them), and for a target
that keeps only the order? And does the gain follow the math? For one linear head the rank inside villages depends
only on the direction of its slope (Cor. 4.3). So the gain of c over tonnes should grow with the label-free
misalignment
    psi_t = 1 - cos_t(b_T, b_c)     cos_t = the correlation, over the target fields (cells of 3+), of the two
                                    heads' predictions after taking out each cell's mean. Signed: below 0 = the
                                    tonnes head orders the other way. For linear heads it is the cosine of the two
                                    slopes in the target within-covariance metric.

Setting: piece 31's country setting. Hold out one country (KEN MWI ZWE TZA ZMB RWA); train on all fields of the
other countries (Burundi and Uganda always train); score each data set of the held-out country. Folds 1-4 only.

Learners (no place model: a place model cannot know a new country):
    Ridge (cropyield.models.ridge; the penalty is chosen on the inner village folds of the train rows):
        A1, M                   the season numbers and the monthly table (cropyield.features)
        P GL GB OE AE TS MK     the stored foundation-model vectors (cropyield.data.load_vectors)
        - a field with no vector gets the training median (as pieces 31 and 12)
        - AE and TS are calendar-year products (no vector before 2017: 15 % of Kenya, a third of Rwanda)
        - MK exists only for the six older data sets. It trains on the fields that have it and is scored where it
          exists (Kenya, the three Malawi sets, the two Zimbabwe sets; not Tanzania, Zambia, Rwanda; in Kenya
          15,326 of 15,328 fields: the two without a vector are left out of MK's scores). Not stacked.
    Boosted trees (cropyield.models.trees): G on M, G_GL on GL
    S   the stack: NNLS (cropyield.models.stack) of the 8 Ridge heads without MK and the 2 trees, as
        cropyield.ladder.add_stacks but inside the training pool: each member predicts each train row from a fit on the
        inner folds (cropyield.splits.inner_folds of the pooled train rows) that did not see it; the weights are learned
        on those predictions, on the same target.

Targets (each made from the train rows only):
    (none)  tonnes per hectare                                                       (piece 31)
    z       z-score per data set                                                     (piece 31)
    c       yield minus its cell mean; cells of 3+ train fields; inputs centred in the cells   (piece 31)
    o       order only: in each train cell of 3+ fields, midrank / (n + 1) - 1/2; inputs centred in the cells;
            the Ridge penalty is chosen with the order labels rebuilt in each inner split
            (scripts/3_rq3_travel/ordinal_target.py, its functions used as they are)
    Trees on c and o get the same centred inputs.

Scores per held-out data set, learner and target:
    rank_inside     cropyield.scores.rank_inside; 2,000 re-draws of villages, seed [SEED, alphabetical place of the data
                    set], so all heads of one data set share the draws
    pair_accuracy   the share of the field pairs inside a cell of 3+ fields that a head orders right (a tie in the
                    truth or in any of the 4 heads of a learner leaves the pair out); each cell the same weight (as
                    the ordinal script); re-drawn with the same villages
    pooled          the mean over the 9 data sets (MK: over its 6) in each re-draw
    paired          c - tonnes, z - tonnes, o - tonnes, c - z per learner, and the stack against GL on each target:
                    per data set (Holm over 9) and pooled
    misalignment    psi_t for each Ridge head and data set; Spearman of psi_t with the gain (rank c - rank tonnes)
                    over all (learner, data set) pairs, permutation p (psi shuffled inside each learner); per learner;
                    per data set; the mean Spearman inside learners and inside data sets; and Prop. 4.4 in numbers:
                    rank_T against cos_T_c x rank_c (the tonnes rank if c had the target's direction)

Step 0 (check): the heads A1, M, GL x tonnes, z, c must give piece 31's predictions (results/31_targets/predictions.parquet,
run new, country setting) to 1e-9 and piece 31's rank inside villages (results/31_targets/ranks.csv).

Writes results/36_objective_everywhere/: reproduce.csv, scores.csv, pooled.csv, paired.csv, misalignment.csv,
misalignment_test.csv, weights.csv, timing.csv, predictions.parquet
Run from the repository folder:   python scripts/3_rq3_travel/36_objective_everywhere.py     (4 processes, 1 thread each;
    about 1 hour on a free machine, 2.5 hours beside other jobs; one held-out country and target: 8 to 26 minutes)
    python scripts/3_rq3_travel/36_objective_everywhere.py MWI some/folder      only these countries, into another folder
    python scripts/3_rq3_travel/36_objective_everywhere.py --scores             the tables again from predictions.parquet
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

OUT = Path("results/36_objective_everywhere")
OLD = Path("results/31_targets")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train
RIDGE = ["A1", "M", "P", "GL", "GB", "OE", "AE", "TS", "MK"]
VECTORS = ["P", "GB", "OE", "AE", "TS", "MK"]               # GL comes with the inputs of piece 31
TREES = {"G": "M", "G_GL": "GL"}                            # boosted trees: name -> input
LEARNERS = RIDGE + list(TREES)
STACKED = [name for name in LEARNERS if name != "MK"]       # MK is missing for 3 scored and 2 train-only data sets
TARGETS = ["", "z", "c", "o"]
CENTRED = {"c", "o"}                                        # these targets get inputs centred in the cells
WHERE_PRESENT = {"MK"}                                      # trains and predicts only where it has a vector
CALENDAR_YEAR = {"AE", "TS"}
HEADS31 = [name + kind for name in ["A1", "M", "GL"] for kind in ["", "z", "c"]]
PAIRS = [("c", ""), ("z", ""), ("o", ""), ("c", "z")]
WORKERS = 4                                                 # 4 processes with 1 thread each
PERMUTATIONS = 10000
STATE = {}                                                  # what each process loads once


def load_module(name, path):
    """Load a script as a module (its name starts with a number or its folder has spaces)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# the input and target rules of piece 31 and of the ordinal script, used as they are (no copy that could drift)
piece31 = load_module("piece31", "scripts/3_rq3_travel/31_targets.py")
ordinal = load_module("ordinal_target", "scripts/3_rq3_travel/ordinal_target.py")


# ---------------------------------------------------------------- inputs

def all_inputs(fields):
    """Every input as it is and centred in the cells: A1, M, GL exactly as piece 31, then the other vectors."""
    inputs, centred = piece31.picture_inputs(fields)
    for name in VECTORS:
        inputs[name] = data.load_vectors(name, fields.field_season_id)
        centred[name] = piece31.centre_in_cells(inputs[name], fields.cell.to_numpy())
    return inputs, centred


def usable(inputs, n):
    """For each learner, the rows it may use: all rows; MK only the rows with a vector."""
    return {name: np.isfinite(inputs[name]).all(axis=1) if name in WHERE_PRESENT else np.ones(n, dtype=bool)
            for name in LEARNERS}


def start_worker():
    """Each process loads the fields and all inputs once and uses one thread."""
    STATE["limit"] = threadpool_limits(1)
    fields = data.load_fields()
    inputs, centred = all_inputs(fields)
    STATE.update(fields=fields, y=fields.yield_t_ha.to_numpy(), cell=fields.cell.to_numpy(), inputs=inputs,
                 centred=centred, has=usable(inputs, len(fields)))


# ---------------------------------------------------------------- fits

def target_of(kind, train):
    """(the rows that train, the target of every row; empty outside them) for one target, from the rows `train`."""
    y = STATE["y"]
    if kind == "o":
        rows, values = ordinal.local_ranks(STATE["cell"], y, train)
        target = np.full(len(y), np.nan)
        target[rows] = values
        return rows, target
    return piece31.make_targets(STATE["fields"], y, train)[kind]


def fit_one(name, kind, train, test):
    """One learner on one target: fit on the rows `train`, predict the rows `test`."""
    fields = STATE["fields"]
    X = (STATE["centred"] if kind in CENTRED else STATE["inputs"])[TREES.get(name, name)]
    if name in TREES:
        rows, target = target_of(kind, train)
        return models.trees(X[rows], target[rows], X[test])
    if kind == "o":
        return ordinal.ordinal_fit(fields, X, STATE["y"], train, test)[0]
    rows, target = target_of(kind, train)                   # as piece31.fit_all
    return models.ridge(X, target, rows, test, splits.inner_folds(fields, rows))


def fit_learners(kind, train, test, names):
    """{learner: predictions of the rows `test`}. A learner fits and predicts only the rows it may use."""
    preds = {}
    for name in names:
        has = STATE["has"][name]
        if not has[test].any():
            continue
        p = np.full(len(test), np.nan)
        p[has[test]] = fit_one(name, kind, train[has[train]], test[has[test]])
        preds[name] = p
    return preds


def fit_country(country, kind):
    """All learners and the stack on one target, with one country held out."""
    started = time.time()
    fields = STATE["fields"]
    train, test = splits.country_split(fields, country)
    preds = fit_learners(kind, train, test, LEARNERS)
    inner = np.full((len(fields), len(STACKED)), np.nan)    # each train row, predicted by fits that did not see it
    for inner_train, inner_test in splits.inner_folds(fields, train):
        found = fit_learners(kind, inner_train, inner_test, STACKED)
        inner[inner_test] = np.column_stack([found[name] for name in STACKED])
    rows, target = target_of(kind, train)
    assert np.isfinite(inner[rows]).all()
    P_test = np.column_stack([preds[name] for name in STACKED])
    preds["S"], weights = models.stack(inner[rows], target[rows], P_test)
    return country, kind, test, preds, dict(zip(STACKED, weights)), time.time() - started


def long_table(fields, country, kind, test, preds):
    """One row per test field and head (a head = learner + target)."""
    meta = fields.iloc[test][["field_season_id", "data_set", "village", "cell"]].reset_index(drop=True)
    y = fields.yield_t_ha.to_numpy()[test]
    table = pd.concat([meta.assign(setting="country", fold=country, learner=name, target=kind, arm=name + kind,
                                   y=y, p=p) for name, p in preds.items()], ignore_index=True)
    return table[np.isfinite(table.p)]


def fit_all(fields, countries):
    """Every (country, target) in 4 processes. Gives the long table, the stack weights and the time of each job."""
    jobs = sorted([(country, kind) for country in countries for kind in TARGETS], key=lambda job: job[0] == "KEN")
    tables, weights, timing = [], [], []
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_worker) as pool:
        futures = [pool.submit(fit_country, country, kind) for country, kind in jobs]
        for future in as_completed(futures):
            country, kind, test, preds, w, seconds = future.result()
            print(f"  {country} target '{kind or 'tonnes'}': {len(test):,} test fields, {seconds / 60:.1f} min",
                  flush=True)
            tables.append(long_table(fields, country, kind, test, preds))
            weights += [{"country": country, "target": kind or "tonnes", "member": m, "weight": v} for m, v in w.items()]
            timing.append({"country": country, "target": kind or "tonnes", "minutes": seconds / 60})
    return pd.concat(tables, ignore_index=True), pd.DataFrame(weights), pd.DataFrame(timing)


# ---------------------------------------------------------------- scores in re-draws

def pair_rates(y, cells, P):
    """Per cell of 3+ fields: the share of its pairs each head orders right (as ordinal.pair_accuracy, per cell).
    A pair with a tie in y or in any head is left out. Gives (cells x heads, the first row of each cell)."""
    rates, first = [], []
    for rows in pd.Series(cells).groupby(cells).indices.values():
        if len(rows) < scores.MIN_CELL:
            continue
        left, right = np.triu_indices(len(rows), k=1)
        a, b = rows[left], rows[right]
        truth = np.sign(y[a] - y[b])
        picks = np.sign(P[a] - P[b])
        keep = (truth != 0) & (picks != 0).all(axis=1)
        if keep.any():
            rates.append((picks[keep] == truth[keep, None]).mean(axis=0))
            first.append(rows[0])
    return np.array(rates), np.array(first)


def start_scorer():
    """A scoring process uses one thread."""
    STATE["limit"] = threadpool_limits(1)


def score_learner(index, here, part):
    """The rank inside villages and the pair accuracy of the 4 heads of one learner on one data set, in each re-draw
    of villages. The draws are made on all fields of the data set (`here`, seed [SEED, index]), so all heads of a
    data set share them; a learner is scored on the fields it predicts (MK has no vector for 2 Kenya fields).
    Gives (data set, learner, {arm: ranks}, {arm: pair accuracies}, cells with pairs, fields scored)."""
    learner = part.learner.iloc[0]
    W = scores.village_draws(here.village.to_numpy(), seed=[scores.SEED, index])
    wide = part.pivot(index="field_season_id", columns="arm", values="p").reindex(here.field_season_id)
    arms = [learner + kind for kind in TARGETS]
    keep = wide[arms].notna().all(axis=1).to_numpy()
    y, cells, W = here.y.to_numpy()[keep], here.cell.to_numpy()[keep], W[:, keep]
    P = wide[arms].to_numpy()[keep]
    ranks = {arm: scores.rank_inside_in_draws(y, P[:, i], cells, W) for i, arm in enumerate(arms)}
    rates, first = pair_rates(y, cells, P)
    times = W[:, first]
    with np.errstate(invalid="ignore", divide="ignore"):
        drawn = (times @ rates) / times.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(drawn[0], ordinal.pair_accuracy(y, cells, P), atol=1e-12, rtol=0)
    pairs = {arm: drawn[:, i] for i, arm in enumerate(arms)}
    return here.data_set.iloc[0], learner, ranks, pairs, len(first), int(keep.sum())


def score_all(pred):
    """score_learner for each data set and learner, in 4 processes. Gives {data set: (ranks, pairs, pair cells)}."""
    order = sorted(data.SCORED)                             # the alphabetical place sets the seed of the re-draws
    found = {}
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_scorer) as pool:
        futures = []
        for name, part in sorted(pred.groupby("data_set"), key=lambda item: -len(item[1])):   # Kenya first
            here = part.drop_duplicates("field_season_id").sort_values("field_season_id")[
                ["field_season_id", "data_set", "village", "cell", "y"]]
            futures += [pool.submit(score_learner, order.index(name), here, rows)
                        for _, rows in part.groupby("learner", sort=False)]
        for future in as_completed(futures):
            data_set, learner, ranks, pairs, pair_cells, n = future.result()
            parts = found.setdefault(data_set, ({}, {}, {}))
            parts[0].update(ranks)
            parts[1].update(pairs)
            parts[2][learner] = pair_cells
        print(f"  scored {len(futures)} (data set, learner) jobs", flush=True)
    return found


# ---------------------------------------------------------------- 0. the check against piece 31

def reproduce(pred, found):
    """The 9 heads of piece 31: our predictions and ranks against results/31_targets (country setting, run new)."""
    countries = list(pred.fold.unique())
    old = pd.read_parquet(OLD / "predictions.parquet", filters=[("run", "=", "new"), ("setting", "=", "country"),
                                                                 ("arm", "in", HEADS31)])
    old = old[old.fold.isin(countries)]
    both = old[["field_season_id", "fold", "arm", "p"]].merge(pred[["field_season_id", "arm", "p"]],
                                                               on=["field_season_id", "arm"], how="left",
                                                               suffixes=("_31", ""))
    lines = []
    for (country, arm), part in both.groupby(["fold", "arm"]):
        gap = (part.p - part.p_31).abs()
        lines.append({"check": "predictions", "where": country, "arm": arm, "n": len(part),
                      "missing": int(part.p.isna().sum()), "ours": np.nan, "piece31": np.nan,
                      "max_abs_difference": float(gap.max()), "match": bool(part.p.notna().all() and gap.max() <= 1e-9)})
    ranks31 = pd.read_csv(OLD / "ranks.csv").query("setting == 'country'").set_index(["data_set", "arm"]).rank_inside
    for data_set, (ranks, _, _) in sorted(found.items()):
        for arm in HEADS31:
            ours, theirs = float(ranks[arm][0]), float(ranks31.loc[(data_set, arm)])
            lines.append({"check": "rank_inside", "where": data_set, "arm": arm, "n": np.nan, "missing": 0,
                          "ours": ours, "piece31": theirs, "max_abs_difference": abs(ours - theirs),
                          "match": abs(ours - theirs) <= 1e-9})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- tables

def no_order_is_zero(values):
    """A re-draw with no order inside villages counts as rank 0 (as cropyield.scores.paired_rank)."""
    return np.nan_to_num(values, nan=0.0)


def note(learner):
    """What to keep in mind when reading a learner's line."""
    return {"MK": "only the six older data sets", "AE": "calendar-year product", "TS": "calendar-year product",
            "G": "trees (not linear)", "G_GL": "trees (not linear)", "S": "stack of 10 (not linear in x)"}.get(learner, "")


def with_a_vector(pred):
    """Side check for AE and TS: the rank inside villages (point value) on only the fields that have the vector."""
    lines = []
    for name in sorted(CALENDAR_YEAR):
        part = pred[pred.learner == name]
        has = pd.Series(np.isfinite(data.load_vectors(name, part.field_season_id)).all(axis=1), index=part.index)
        for (data_set, arm), rows in part.groupby(["data_set", "arm"]):
            rows = rows.sort_values("field_season_id")
            keep = has.loc[rows.index].to_numpy()
            lines.append({"data_set": data_set, "arm": arm, "share_with_vector": float(keep.mean()),
                          "rank_inside_with_vector": scores.rank_inside(rows.y.to_numpy()[keep], rows.p.to_numpy()[keep],
                                                                        rows.cell.to_numpy()[keep])})
    return pd.DataFrame(lines)


def score_lines(pred, found):
    """One line per data set, learner and target: the rank inside villages and the pair accuracy, 95 % intervals."""
    heads = pred.drop_duplicates("arm").set_index("arm")[["learner", "target"]]
    country = pred.drop_duplicates("data_set").set_index("data_set").fold
    lines = []
    for data_set, (ranks, pairs, pair_cells) in sorted(found.items()):
        part = pred[pred.data_set == data_set].sort_values("field_season_id")
        for arm, drawn in ranks.items():
            rows = part[part.arm == arm]
            y, p, cells = rows.y.to_numpy(), rows.p.to_numpy(), rows.cell.to_numpy()
            learner, kind = heads.loc[arm]
            line = {"data_set": data_set, "country": country[data_set], "learner": learner, "target": kind or "tonnes",
                    "arm": arm, "n_fields": len(y), "n_in_large_cells": int((scores.cell_size(cells) >= scores.MIN_CELL).sum()),
                    "rank_inside": float(drawn[0])}
            line["rank_inside_low"], line["rank_inside_high"] = scores.interval(drawn)
            if arm in pairs:
                line["pair_accuracy"] = float(pairs[arm][0])
                line["pair_accuracy_low"], line["pair_accuracy_high"] = scores.interval(pairs[arm])
                line["pair_cells"] = pair_cells[learner]
            line["r2"] = scores.r2(y, p) if kind in ("", "z") else np.nan      # a level only means something for tonnes
            line["note"] = note(learner)
            lines.append(line)
    table = pd.DataFrame(lines)
    side = with_a_vector(pred)
    return table.merge(side, on=["data_set", "arm"], how="left")


def pooled_draws(found, arm, which):
    """The mean over the data sets that have this head, in each re-draw. which = 0 (rank) or 1 (pair accuracy)."""
    values = [no_order_is_zero(parts[which][arm]) for _, parts in sorted(found.items()) if arm in parts[which]]
    return (np.mean(values, axis=0), len(values)) if values else (None, 0)


def pooled_table(pred, found):
    """The pooled rank inside villages and pair accuracy of every head, with 95 % intervals."""
    lines = []
    for (learner, kind), _ in pred.groupby(["learner", "target"], sort=False):
        arm = learner + kind
        rank, n = pooled_draws(found, arm, 0)
        pair, _ = pooled_draws(found, arm, 1)
        line = {"learner": learner, "target": kind or "tonnes", "arm": arm, "data_sets": n,
                "rank_inside": float(rank[0]), "pair_accuracy": float(pair[0]) if pair is not None else np.nan}
        line["rank_inside_low"], line["rank_inside_high"] = scores.interval(rank)
        line["pair_accuracy_low"], line["pair_accuracy_high"] = scores.interval(pair) if pair is not None else (np.nan,) * 2
        line["note"] = note(learner)
        lines.append(line)
    order = {name: i for i, name in enumerate(LEARNERS + ["S"])}
    return pd.DataFrame(lines).sort_values(["learner", "target"], key=lambda c: c.map(order) if c.name == "learner"
                                           else c.map({"tonnes": 0, "z": 1, "c": 2, "o": 3})).reset_index(drop=True)


def comparisons():
    """The paired comparisons: (what is compared, head a, head b)."""
    out = [(f"{a or 'tonnes'} - {b or 'tonnes'}", learner + a, learner + b)
           for learner in LEARNERS + ["S"] for a, b in PAIRS]
    out += [("stack - GL", "S" + kind, "GL" + kind) for kind in TARGETS]
    return out


def paired_table(found):
    """Head a minus head b on the same fields and re-draws: per data set (Holm over 9) and pooled."""
    lines = []
    for comparison, a, b in comparisons():
        for which, metric in [(0, "rank_inside"), (1, "pair_accuracy")]:
            per_set, differences = [], []
            for data_set, parts in sorted(found.items()):
                if a not in parts[which] or b not in parts[which]:
                    continue
                difference = no_order_is_zero(parts[which][a]) - no_order_is_zero(parts[which][b])
                low, high = scores.interval(difference)
                per_set.append({"comparison": comparison, "a": a, "b": b, "metric": metric, "data_set": data_set,
                                "a_value": float(parts[which][a][0]), "b_value": float(parts[which][b][0]),
                                "difference": float(difference[0]), "low": low, "high": high,
                                "p": scores.p_value(difference)})
                differences.append(difference)
            if not per_set:
                continue
            holm = scores.holm([line["p"] for line in per_set], len(data.SCORED))
            for line, p in zip(per_set, holm):
                line["p_holm"] = p
            pooled = np.mean(differences, axis=0)
            low, high = scores.interval(pooled)
            lines += per_set + [{"comparison": comparison, "a": a, "b": b, "metric": metric, "data_set": "pooled",
                                 "data_sets": len(differences), "difference": float(pooled[0]), "low": low,
                                 "high": high, "p": scores.p_value(pooled),
                                 "wins": sum(line["difference"] > 0 for line in per_set),
                                 "holm_wins": sum(line["difference"] > 0 and line["p_holm"] < 0.05 for line in per_set),
                                 "holm_losses": sum(line["difference"] < 0 and line["p_holm"] < 0.05 for line in per_set)}]
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 6. the math test

def within_cosine(a, b, cells):
    """cos_t: the correlation of two predictions after taking out each cell's mean (cells of 3+ fields)."""
    big = scores.cell_size(cells) >= scores.MIN_CELL
    a, b = scores.centred(a[big], cells[big]), scores.centred(b[big], cells[big])
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def misalignment(pred, found):
    """For each head and data set: cos_t and psi_t = 1 - cos_t of tonnes against c (and z, o), and the gains.
    Only the Ridge heads are linear (linear = True); the trees and the stack are there to look at, not tested.
    predicted_rank_T = cos_T_c x rank_c: the tonnes rank if the c head had the target's direction (Prop. 4.4)."""
    lines = []
    for data_set, (ranks, _, _) in sorted(found.items()):
        wide = pred[pred.data_set == data_set].pivot(index="field_season_id", columns="arm", values="p").sort_index()
        cells = pred[pred.data_set == data_set].drop_duplicates("field_season_id").set_index("field_season_id") \
            .loc[wide.index].cell.to_numpy()
        for learner in LEARNERS + ["S"]:
            if learner + "c" not in ranks:
                continue
            p = {kind: wide[learner + kind].to_numpy() for kind in TARGETS}
            keep = np.isfinite(np.column_stack(list(p.values()))).all(axis=1)     # MK: the fields with a vector
            p = {kind: values[keep] for kind, values in p.items()}
            rank = {kind: float(ranks[learner + kind][0]) for kind in TARGETS}
            line = {"learner": learner, "data_set": data_set, "linear": learner in RIDGE, "n_fields": int(keep.sum())}
            for kind in ["c", "z", "o"]:
                line[f"cos_T_{kind}"] = within_cosine(p[""], p[kind], cells[keep])
                line[f"psi_{kind}"] = 1.0 - line[f"cos_T_{kind}"]
            line["cos_c_o"] = within_cosine(p["c"], p["o"], cells[keep])
            line.update({f"rank_{kind or 'T'}": rank[kind] for kind in TARGETS})
            line.update({f"gain_{kind}": rank[kind] - rank[""] for kind in ["c", "z", "o"]})
            line["predicted_rank_T"] = line["cos_T_c"] * rank["c"]
            lines.append(line)
    return pd.DataFrame(lines)


def rank_correlation(a, b):
    """The Pearson correlation of two rank vectors (= the Spearman of the values they rank)."""
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def p_values(observed, drawn):
    """Permutation p: one-sided (a value this high or higher) and two-sided. A permuted value equal to the observed
    one up to rounding (1e-12) counts as reached: with few data sets many permutations tie with it."""
    return {"spearman": observed, "p_above": (1 + np.sum(drawn >= observed - 1e-12)) / (1 + PERMUTATIONS),
            "p_two_sided": (1 + np.sum(np.abs(drawn) >= abs(observed) - 1e-12)) / (1 + PERMUTATIONS)}


def permutation_spearman(x, y, groups, seed):
    """Spearman of x and y, and its permutation p: x shuffled inside each group. Shuffling x shuffles its ranks,
    so the ranks are taken once."""
    rank_x, rank_y = rankdata(x), rankdata(y)
    observed = scores.spearman(x, y)
    rng = np.random.default_rng(seed)
    index = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    drawn = np.empty(PERMUTATIONS)
    for i in range(PERMUTATIONS):
        shuffled = rank_x.copy()
        for rows in index:
            shuffled[rows] = rank_x[rng.permutation(rows)]
        drawn[i] = rank_correlation(shuffled, rank_y)
    return p_values(observed, drawn)


def mean_spearman_inside(x, y, groups, seed):
    """The mean over the groups of the Spearman of x and y inside each group, and its permutation p
    (x shuffled inside each group): only the association inside the groups counts."""
    index = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    ranks = [(rankdata(x[rows]), rankdata(y[rows])) for rows in index]
    observed = float(np.mean([scores.spearman(x[rows], y[rows]) for rows in index]))
    rng = np.random.default_rng(seed)
    drawn = np.empty(PERMUTATIONS)
    for i in range(PERMUTATIONS):
        drawn[i] = np.mean([rank_correlation(rx[rng.permutation(len(rx))], ry) for rx, ry in ranks])
    return p_values(observed, drawn)


def size_check(table):
    """Prop. 4.4 in numbers: is rank_T close to cos_T_c x rank_c (c taken as the target's direction)?
    Mean absolute error of that prediction, against the error of saying rank_T = rank_c (no misalignment)."""
    error = (table.rank_T - table.predicted_rank_T).abs()
    return {"test": "side: rank_T against cos_T_c x rank_c (Prop. 4.4)", "target": "c", "learners": "all Ridge",
            "pairs": len(table), "spearman": scores.spearman(table.predicted_rank_T.to_numpy(), table.rank_T.to_numpy()),
            "mae_cos_times_rank_c": float(error.mean()), "mae_rank_c": float((table.rank_T - table.rank_c).abs().mean()),
            "mean_rank_T_minus_predicted": float((table.rank_T - table.predicted_rank_T).mean())}


def math_test(table):
    """Does the gain of c (z, o) over tonnes grow with psi_t? Over all (learner, data set) pairs and per learner.
    Only the linear (Ridge) heads are tested."""
    table = table[table.linear].reset_index(drop=True)
    lines = []
    tests = [("c", "learner", "main: psi shuffled inside each learner"),
             ("c", "data_set", "side: psi shuffled inside each data set"),
             ("z", "learner", "side: z, psi_z shuffled inside each learner"),
             ("o", "learner", "side: order, psi_o shuffled inside each learner")]
    for i, (kind, group, what) in enumerate(tests):
        found = permutation_spearman(table[f"psi_{kind}"].to_numpy(), table[f"gain_{kind}"].to_numpy(),
                                     table[group].to_numpy(), [models.SEED, 21, i])
        lines.append({"test": what, "target": kind, "learners": "all Ridge", "pairs": len(table), **found,
                      "negative_cos": int((table[f"cos_T_{kind}"] < 0).sum()),
                      "positive_gains": int((table[f"gain_{kind}"] > 0).sum())})
    for j, (learner, part) in enumerate(table.groupby("learner", sort=False)):
        found = permutation_spearman(part.psi_c.to_numpy(), part.gain_c.to_numpy(), np.zeros(len(part)),
                                     [models.SEED, 22, j])
        lines.append({"test": "per learner: over its data sets", "target": "c", "learners": learner,
                      "pairs": len(part), **found, "negative_cos": int((part.cos_T_c < 0).sum()),
                      "positive_gains": int((part.gain_c > 0).sum())})
    for j, (data_set, part) in enumerate(table.groupby("data_set", sort=True)):
        found = permutation_spearman(part.psi_c.to_numpy(), part.gain_c.to_numpy(), np.zeros(len(part)),
                                     [models.SEED, 23, j])
        lines.append({"test": f"per data set: over its learners ({data_set})", "target": "c", "learners": "all Ridge",
                      "pairs": len(part), **found, "negative_cos": int((part.cos_T_c < 0).sum()),
                      "positive_gains": int((part.gain_c > 0).sum())})
    for i, group in enumerate(["learner", "data_set"]):
        found = mean_spearman_inside(table.psi_c.to_numpy(), table.gain_c.to_numpy(), table[group].to_numpy(),
                                     [models.SEED, 24, i])
        lines.append({"test": f"side: mean of the Spearmans inside each {group.replace('_', ' ')}", "target": "c",
                      "learners": "all Ridge", "pairs": len(table), **found})
    lines.append(size_check(table))
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- summary

def summary(check, pooled, paired, test, timing):
    """A compact print of the main numbers."""
    print(f"\n0. check against piece 31: {int(check.match.sum())} of {len(check)} match; largest difference "
          f"{check.max_abs_difference.max():.2e}")
    print("\npooled rank inside villages (9 data sets; MK 6), [95 % interval]:")
    show = pooled.assign(cell=lambda t: t.rank_inside.map("{:.3f}".format) + " [" + t.rank_inside_low.map("{:.3f}".format)
                         + ", " + t.rank_inside_high.map("{:.3f}".format) + "]")
    print(show.pivot(index="learner", columns="target", values="cell").reindex(index=LEARNERS + ["S"],
                                                                               columns=["tonnes", "z", "c", "o"]).to_string())
    pooled_lines = paired[(paired.data_set == "pooled") & (paired.metric == "rank_inside")]
    print("\npaired, pooled rank inside villages: difference [interval] p | wins of 9 | Holm wins / losses")
    for _, line in pooled_lines.iterrows():
        print(f"  {line.a:>7} vs {line.b:<7} {line.difference:+.3f} [{line.low:+.3f}, {line.high:+.3f}] p {line.p:.4f}"
              f" | {int(line.wins)}/{int(line.data_sets)} | {int(line.holm_wins)} / {int(line.holm_losses)}")
    print("\nmath test (Spearman of psi_t = 1 - cos_t with the gain):")
    print(test.round(4).to_string(index=False))
    print(f"\nfit minutes: {timing.minutes.sum():.1f} in all jobs (4 processes)")


if __name__ == "__main__":
    rescore = "--scores" in sys.argv                        # the tables again from the saved predictions, no fit
    args = [arg for arg in sys.argv[1:] if arg != "--scores"]
    countries = args[0].split(",") if args else HELD
    out = Path(args[1]) if len(args) > 1 else OUT
    started = time.time()
    fields = data.load_fields()                             # open rows only (fold 0 and its 2 km ring are not in them)
    assert fields.fold.isin(splits.OPEN_FOLDS).all()
    out.mkdir(parents=True, exist_ok=True)

    if rescore:
        pred = pd.read_parquet(out / "predictions.parquet")
        timing = pd.read_csv(out / "timing.csv").fillna({"target": "tonnes"})     # an empty target = tonnes
        timing.to_csv(out / "timing.csv", index=False)
        pd.read_csv(out / "weights.csv").fillna({"target": "tonnes"}).to_csv(out / "weights.csv", index=False)
    else:
        print("fit", flush=True)
        pred, weights, timing = fit_all(fields, countries)
        pred = pred.sort_values(["data_set", "arm", "field_season_id"]).reset_index(drop=True)
        pred.to_parquet(out / "predictions.parquet", index=False)          # kept before the scores
        weights.to_csv(out / "weights.csv", index=False)
        timing.to_csv(out / "timing.csv", index=False)

    print("score", flush=True)
    found = score_all(pred)
    with threadpool_limits(4):
        check = reproduce(pred, found)
        check.to_csv(out / "reproduce.csv", index=False)
        if not check.match.all():
            print("CHECK FAILED: the heads of piece 31 differ", flush=True)
        score_lines(pred, found).to_csv(out / "scores.csv", index=False)
        pooled = pooled_table(pred, found)
        pooled.to_csv(out / "pooled.csv", index=False)
        paired = paired_table(found)
        paired.to_csv(out / "paired.csv", index=False)
        table = misalignment(pred, found)
        table.to_csv(out / "misalignment.csv", index=False)
        test = math_test(table)
        test.to_csv(out / "misalignment_test.csv", index=False)
    summary(check, pooled, paired, test, timing)
    print(f"\nall done in {(time.time() - started) / 60:.1f} minutes", flush=True)
