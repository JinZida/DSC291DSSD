"""16  Transfer matrix: does a head trained in ONE other data set order the fields of a village as
well as a head trained at home? Does the answer hang on Kenya, or on One Acre Fund?

The hypothesis under test (from a research advisor): inside a village, pictures and yield are tied
in the same way in each country. Then a head on target "c" (the yield minus the mean of its
village-season) that was trained abroad orders the fields of a village as well as a head trained at
home, while a head on tonnes loses skill abroad (the slopes between villages and between countries
enter its weights). The theory says: c-head cosines near 1 and more alike than tonnes-head cosines,
and the c advantage does not hang on Kenya alone.

Inputs, targets and heads as in 06: A1 (10 season numbers) and GL (Galileo-tiny vectors); a head on
tonnes ("A1", "GL") and a head on "c" ("A1c", "GLc"), whose inputs are centred in the cells. Ridge,
penalty chosen on the inner folds of the train rows.

The trainings. Each one is a set of data sets whose open fields all train:
    home          06's village setting inside the target data set (folds 1-4): the reference
    country       06's country setting: all data sets of the other countries (Burundi, Uganda too)
    no_kenya      the same without kenya_oaf (targets outside Kenya)
    kenya_only    kenya_oaf alone (targets outside Kenya)
    other_family  the data sets of the other family AND of other countries. The family comes from
                  labels.dataset: one_acre_fund_* = "oaf", else "other"
    source        ONE data set (all 11), for each target data set of another country (the matrix)

The scores, on the fields of each target data set (9):
    rank inside villages (crop.scores.rank_inside) of each head; for the pooled trainings, with
    2,000 paired re-draws of villages: c - tonnes, the gaps to home, and the interaction
    (c - tonnes)there - (c - tonnes)home, with 95 % intervals and p.
    The transfer cosine of a head against the target's own home c head: take the cell mean out of
    both predictions (fields of cells with 3+), correlate, divide by sqrt(product of the split-half
    reliabilities). Split-half: inside each data set the villages are dealt once at random into
    halves A and B; each head is fitted again on the train rows of A and on those of B.
        cosine_half = mean corr(a half of the one head, a half of the home head) / sqrt(r_one * r_home)
                      with r = corr(half A, half B) of one head. All parts have half the rows.
        cosine_full = corr(the two full heads) / sqrt(SB(r_one) * SB(r_home)),
                      SB(r) = 2r / (1 + r) (Spearman-Brown: the reliability of a head on all rows)

Steps:
    1. inputs:   A1 and GL, as they are and centred in the cells (as in 06)
    2. fit:      each training with its two halves; predict the target fields
    3. check:    home and country predictions and ranks of A1 A1c GL GLc against 06 (to 1e-9)
    4. scores:   the matrix, the pooled trainings with re-draws, the cosines, the summary

Writes results/16_transfer_matrix/: check_06.csv, predictions.parquet (all rows, full heads only),
matrix.csv, settings.csv, cosines.csv, summary.csv
Run from the repository folder:   python experiments/16_transfer_matrix.py      (about 50 minutes)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, features, models, scores, splits

OUT = Path("results/16_transfer_matrix")
OLD = Path("results/06_targets")
PICTURES = ["A1", "GL"]
KINDS = ["", "c"]
HEADS = [name + kind for name in PICTURES for kind in KINDS]
SOURCES = data.SCORED + data.TRAIN_ONLY
PARTS = ["full", "A", "B"]
POOLED = ["country", "no_kenya", "kenya_only", "other_family"]
KENYA = "kenya_oaf"
GOOD_RELIABILITY = 0.3          # a side cut for the cosine summary: both split-half r at least this


# ---------------------------------------------------------------- 1. inputs

def centre_in_cells(X, cell):
    """As in 06_targets.py: each column minus its mean in the cell, rounded to 9 decimals."""
    code, names = pd.factorize(cell)
    there = np.isfinite(X)
    total, count = np.zeros((len(names), X.shape[1])), np.zeros((len(names), X.shape[1]))
    np.add.at(total, code, np.where(there, X, 0.0))
    np.add.at(count, code, there)
    with np.errstate(invalid="ignore"):
        return np.round(X - (total / count)[code], 9)


def picture_inputs(df):
    """As in 06_targets.py, A1 and GL only: as they are, and centred in the cells."""
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    ids = df.field_season_id
    inputs = {"A1": A1.reindex(ids).to_numpy(), "GL": data.load_vectors("GL", ids)}
    centred = {name: centre_in_cells(X, df.cell.to_numpy()) for name, X in inputs.items()}
    return inputs, centred


def families(df):
    """The family of each data set: "oaf" when all its labels say one_acre_fund_*, "other" when none do."""
    label = data.query("select field_season_id, dataset from labels")
    label = label.set_index("field_season_id").dataset.reindex(df.field_season_id)
    oaf = pd.Series(label.str.startswith("one_acre_fund").to_numpy(), index=df.data_set.to_numpy())
    share = oaf.groupby(level=0).mean()
    assert share.isin([0.0, 1.0]).all(), share
    return {name: "oaf" if value == 1.0 else "other" for name, value in share.items()}


def village_halves(df):
    """True = half A. Inside each data set (number i in name order, seed [SEED, 16, i]) the villages
    are dealt once at random: the first half of the deal is A."""
    half_a = np.zeros(len(df), dtype=bool)
    for i, name in enumerate(sorted(df.data_set.unique())):
        here = (df.data_set == name).to_numpy()
        villages = np.unique(df.village[here])
        order = np.random.default_rng([models.SEED, 16, i]).permutation(len(villages))
        in_a = set(villages[order[:len(villages) // 2]])
        half_a[here] = df.village[here].isin(in_a).to_numpy()
    return half_a


# ---------------------------------------------------------------- 2. fit

def make_targets(df, y, train):
    """As in 06_targets.py (tonnes and c only): {kind: (the rows that train, the target of each row)}."""
    tonnes = np.full(len(y), np.nan)
    tonnes[train] = y[train]
    cell = df.cell.to_numpy()
    large = train[scores.cell_size(cell[train]) >= scores.MIN_CELL]
    centred = np.full(len(y), np.nan)
    centred[large] = scores.centred(y[large], cell[large])
    return {"": (train, tonnes), "c": (large, centred)}


def fit_heads(df, y, inputs, centred, train, test):
    """The 4 heads fitted on the rows `train`, as in 06_targets.py fit_all. Gives {head: p of `test`}.
    (An inner fold with no train row is left out; that never happens in 06's fits.)"""
    targets = make_targets(df, y, train)
    preds = {}
    for name in PICTURES:
        for kind in KINDS:
            rows, target = targets[kind]
            X = centred[name] if kind == "c" else inputs[name]
            inner = [(a, b) for a, b in splits.inner_folds(df, rows) if len(a) > 0]
            preds[name + kind] = (models.ridge(X, target, rows, test, inner) if len(rows) > 0 and inner
                                  else np.full(len(test), np.nan))
    return preds


def fit_three(df, y, inputs, centred, half_a, train, test):
    """The heads on all train rows, on their half A and on their half B. Gives {(head, part): p}."""
    out = {}
    for part, rows in [("full", train), ("A", train[half_a[train]]), ("B", train[~half_a[train]])]:
        for head, p in fit_heads(df, y, inputs, centred, rows, test).items():
            out[head, part] = p
    return out


def trained_on(df, y, inputs, centred, half_a, sets):
    """Train on all fields of the data sets `sets`; predict every scored field of another country.
    Gives {(head, part): p}, one value per row of df (empty where not predicted)."""
    train = splits.rows(df.data_set.isin(sets))
    countries = set(df.country_iso3[df.data_set.isin(sets)])
    test = splits.rows(df.data_set.isin(data.SCORED) & ~df.country_iso3.isin(countries))
    out = {}
    for key, p in fit_three(df, y, inputs, centred, half_a, train, test).items():
        out[key] = np.full(len(df), np.nan)
        out[key][test] = p
    return out


def trained_home(df, y, inputs, centred, half_a, data_set):
    """06's village setting inside one data set: test = fold k, train = its other folds minus the 2 km gap."""
    here = (df.data_set == data_set).to_numpy()
    out = {}
    for k in splits.OPEN_FOLDS:
        train, test = splits.village_split(df, k)
        train, test = train[here[train]], test[here[test]]
        for key, p in fit_three(df, y, inputs, centred, half_a, train, test).items():
            out.setdefault(key, np.full(len(df), np.nan))[test] = p
    return out


def trainings(df, family):
    """For each target data set: the list of (setting, source, the data sets that train)."""
    country = df.groupby("data_set").country_iso3.first().to_dict()
    plan = {}
    for target in data.SCORED:
        abroad = [s for s in SOURCES if country[s] != country[target]]
        plan[target] = [("country", "all abroad", abroad)]
        if country[target] != country[KENYA]:
            plan[target] += [("no_kenya", "abroad minus kenya_oaf", [s for s in abroad if s != KENYA]),
                             ("kenya_only", KENYA, [KENYA])]
        plan[target] += [("other_family", "abroad, family not " + family[target],
                          [s for s in abroad if family[s] != family[target]])]
        plan[target] += [("source", s, [s]) for s in abroad]
    return plan


def fit_everything(df, y, inputs, centred, half_a, plan):
    """Every training of the plan (each set of data sets fitted once) and the home heads.
    Gives {(target, setting, source): {(head, part): p of the target's rows}}, rows in field-id order."""
    fitted, out = {}, {}
    for target, lines in plan.items():
        rows = splits.rows(df.data_set == target)
        home = trained_home(df, y, inputs, centred, half_a, target)
        out[target, "home", target] = {key: p[rows] for key, p in home.items()}
        for setting, source, sets in lines:
            key = tuple(sorted(sets))
            if key not in fitted:
                fitted[key] = trained_on(df, y, inputs, centred, half_a, sets)
            out[target, setting, source] = {k: p[rows] for k, p in fitted[key].items()}
        print(f"  {target}: home and {len(lines)} trainings done ({len(fitted)} sets fitted so far)")
    return out


def long_table(df, found, family):
    """One row per target field, training and head (the full heads only)."""
    tables = []
    for (target, setting, source), preds in found.items():
        fields = df[df.data_set == target][["field_season_id", "data_set", "village", "cell", "yield_t_ha"]]
        fields = fields.rename(columns={"yield_t_ha": "y"}).reset_index(drop=True)
        for head in HEADS:
            tables.append(fields.assign(setting=setting, source=source, family=family[target], arm=head,
                                        p=preds[head, "full"]))
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- 3. check against 06

def check_06(pred):
    """Home = 06's village setting, country = 06's country setting: the same predictions and ranks?"""
    old = pd.read_parquet(OLD / "predictions.parquet", columns=["setting", "arm", "field_season_id", "p", "run"],
                          filters=[("run", "==", "new"), ("arm", "in", HEADS)])
    mine = pred[pred.setting.isin(["home", "country"])].copy()
    mine["setting"] = mine.setting.replace({"home": "village"})
    both = mine.merge(old, on=["setting", "arm", "field_season_id"], suffixes=("", "_06"), how="left")
    lines = []
    for (setting, arm), part in both.groupby(["setting", "arm"]):
        lines.append({"what": "prediction", "setting": setting, "arm": arm, "n": len(part),
                      "missing_in_06": int(part.p_06.isna().sum()),
                      "max_abs_difference": float(np.abs(part.p - part.p_06).max())})
    ranks = scores.rank_table(mine, by=("setting", "data_set", "arm"))
    old_ranks = pd.read_csv(OLD / "ranks.csv")
    joined = ranks.merge(old_ranks, on=["setting", "data_set", "arm"], suffixes=("", "_06"))
    for column in ["rank_inside", "rank_inside_low", "rank_inside_high", "r2", "bias", "rmse"]:
        lines.append({"what": column, "setting": "both", "arm": "all", "n": len(joined), "missing_in_06": 0,
                      "max_abs_difference": float(np.abs(joined[column] - joined[column + "_06"]).max())})
    return pd.DataFrame(lines), ranks


# ---------------------------------------------------------------- 4. scores

def point_ranks(pred):
    """The rank inside villages of each target, training and head (point values)."""
    lines = []
    for (data_set, setting, source, arm), part in pred.groupby(["data_set", "setting", "source", "arm"], sort=False):
        lines.append({"target": data_set, "setting": setting, "source": source, "arm": arm,
                      "rank_inside": scores.rank_inside(part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy())})
    return pd.DataFrame(lines)


def matrix(points, df, family):
    """The single-source transfers: the rank of each head, its home rank, the gap and the interaction."""
    home = points[points.setting == "home"].pivot(index="target", columns="arm", values="rank_inside")
    wide = points[points.setting == "source"].pivot(index=["source", "target"], columns="arm",
                                                     values="rank_inside").reset_index()
    country = df.groupby("data_set").country_iso3.first()
    size = df.groupby("data_set").size()
    wide["source_country"] = wide.source.map(country)
    wide["target_country"] = wide.target.map(country)
    wide["source_fields"] = wide.source.map(size)
    wide["source_family"] = wide.source.map(family)
    wide["target_family"] = wide.target.map(family)
    for name in PICTURES:
        wide[f"{name}_home"] = wide.target.map(home[name])
        wide[f"{name}c_home"] = wide.target.map(home[name + "c"])
        wide[f"{name}_gap"] = wide[name] - wide[f"{name}_home"]
        wide[f"{name}c_gap"] = wide[name + "c"] - wide[f"{name}c_home"]
        wide[f"{name}_c_minus_tonnes"] = wide[name + "c"] - wide[name]
        wide[f"{name}_interaction"] = wide[f"{name}_c_minus_tonnes"] - (wide[f"{name}c_home"] - wide[f"{name}_home"])
    return wide


def drawn_ranks(y, p, cells, W):
    """The rank inside villages in each re-draw; no order = 0 (as in crop.scores.paired_rank)."""
    return np.nan_to_num(scores.rank_inside_in_draws(y, p, cells, W), nan=0.0)


def with_interval(values):
    """Point value, 95 % interval and p of one paired difference over the re-draws."""
    low, high = scores.interval(values)
    return float(values[0]), low, high, scores.p_value(values)


def settings_table(pred):
    """The pooled trainings against home, on the same re-draws of villages for each target."""
    lines = []
    for target, part in pred[pred.setting.isin(["home", *POOLED])].groupby("data_set", sort=False):
        home = part[(part.setting == "home") & (part.arm == HEADS[0])].sort_values("field_season_id")
        y, cells = home.y.to_numpy(), home.cell.to_numpy()
        W = scores.village_draws(home.village.to_numpy())
        draws = {}
        for (setting, arm), rows in part.groupby(["setting", "arm"], sort=False):
            rows = rows.sort_values("field_season_id")
            assert (rows.field_season_id.to_numpy() == home.field_season_id.to_numpy()).all()
            draws[setting, arm] = drawn_ranks(y, rows.p.to_numpy(), cells, W)
        for setting in [s for s in POOLED if (s, "GL") in draws]:
            for name in PICTURES:
                tonnes, c = draws[setting, name], draws[setting, name + "c"]
                tonnes_home, c_home = draws["home", name], draws["home", name + "c"]
                line = {"target": target, "setting": setting, "picture": name,
                        "source": part[part.setting == setting].source.iloc[0],
                        "rank_tonnes": tonnes[0], "rank_c": c[0],
                        "rank_tonnes_home": tonnes_home[0], "rank_c_home": c_home[0]}
                for label, values in [("c_minus_tonnes", c - tonnes), ("tonnes_gap", tonnes - tonnes_home),
                                      ("c_gap", c - c_home), ("interaction", (c - tonnes) - (c_home - tonnes_home))]:
                    line[label], line[label + "_low"], line[label + "_high"], line[label + "_p"] = with_interval(values)
                lines.append(line)
    return pd.DataFrame(lines)


def safe_corr(a, b):
    """Pearson correlation; empty when one side is constant or missing."""
    if len(a) < 3 or not (np.isfinite(a).all() and np.isfinite(b).all()) or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearman_brown(r):
    """The reliability of a head on all rows from the correlation of its two half heads."""
    return 2 * r / (1 + r)


def cosine(one, home, cells, same_rows):
    """The transfer cosine of the head `one` against the home c head `home` on one target.
    one, home = {part: p}. With `same_rows` the two heads share train rows: then only the crossed
    halves (A with B, B with A) count, so no half meets its own noise."""
    big = scores.cell_size(cells) >= scores.MIN_CELL
    c1 = {part: scores.centred(p[big], cells[big]) for part, p in one.items()}
    c2 = {part: scores.centred(p[big], cells[big]) for part, p in home.items()}
    r1, r2 = safe_corr(c1["A"], c1["B"]), safe_corr(c2["A"], c2["B"])
    pairs = [("A", "B"), ("B", "A")] if same_rows else [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]
    cross = np.mean([safe_corr(c1[a], c2[b]) for a, b in pairs])
    raw = safe_corr(c1["full"], c2["full"])
    ok = r1 > 0 and r2 > 0
    return {"r_one_half": r1, "r_home_half": r2, "corr_halves": cross, "corr_full": raw,
            "cosine_half": cross / np.sqrt(r1 * r2) if ok else np.nan,
            "cosine_full": raw / np.sqrt(spearman_brown(r1) * spearman_brown(r2)) if ok else np.nan}


def cosines(found, df):
    """The cosine of each head (tonnes and c) of each training against the target's home c head."""
    lines = []
    for (target, setting, source), preds in found.items():
        cells = df.cell.to_numpy()[(df.data_set == target).to_numpy()]
        home = found[target, "home", target]
        for name in PICTURES:
            reference = {part: home[name + "c", part] for part in PARTS}
            for kind in KINDS:
                if setting == "home" and kind == "c":
                    continue                                  # the home c head against itself: 1 by its making
                one = {part: preds[name + kind, part] for part in PARTS}
                lines.append({"target": target, "setting": setting, "source": source, "picture": name,
                              "head": "c" if kind == "c" else "tonnes",
                              **cosine(one, reference, cells, same_rows=setting == "home")})
    return pd.DataFrame(lines)


def spread(values):
    """Median, quartiles, share above 0.8 and above 1, and the count of one column of cosines."""
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return {"n": 0}
    return {"n": len(v), "median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)),
            "q75": float(np.quantile(v, 0.75)), "iqr": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)),
            "sd": float(np.std(v)), "share_above_0.8": float(np.mean(v > 0.8)), "share_above_1": float(np.mean(v > 1))}


def summary(settings, wide, cos):
    """The numbers the hypothesis needs, one line each."""
    lines = []
    # A. pooled trainings: medians over the target data sets
    for setting, part in settings.groupby("setting", sort=False):
        for name, rows in part.groupby("picture", sort=False):
            for subset, chosen in [("all targets", rows), ("targets outside Kenya", rows[rows.target != KENYA])]:
                if len(chosen) == 0 or (setting != "country" and subset == "all targets"):
                    continue
                lines.append({"block": "pooled", "group": f"{setting}, {subset}", "picture": name, "n": len(chosen),
                              **{f"median_{c}": float(chosen[c].median()) for c in
                                 ["rank_tonnes", "rank_c", "rank_tonnes_home", "rank_c_home",
                                  "c_minus_tonnes", "tonnes_gap", "c_gap", "interaction"]},
                              "interaction_above_0": int((chosen.interaction > 0).sum()),
                              "interaction_low_above_0": int((chosen.interaction_low > 0).sum()),
                              "interaction_high_below_0": int((chosen.interaction_high < 0).sum()),
                              "c_gap_at_least_0": int((chosen.c_gap >= 0).sum()),
                              "c_gap_high_below_0": int((chosen.c_gap_high < 0).sum()),
                              "tonnes_gap_high_below_0": int((chosen.tonnes_gap_high < 0).sum())})
    # B. the single-source matrix: medians over pairs, and the median over targets of the median over sources
    groups = [("all pairs", wide), ("source not Kenya", wide[wide.source != KENYA]),
              ("source Kenya", wide[wide.source == KENYA]),
              ("same family", wide[wide.source_family == wide.target_family]),
              ("other family", wide[wide.source_family != wide.target_family])]
    groups += [(f"source={s}", wide[wide.source == s]) for s in SOURCES]
    groups += [(f"target={t}", wide[wide.target == t]) for t in data.SCORED]
    for group, rows in groups:
        for name in PICTURES:
            line = {"block": "matrix", "group": group, "picture": name, "n": len(rows)}
            for label, column in [("rank_tonnes", name), ("rank_c", name + "c"), ("tonnes_gap", f"{name}_gap"),
                                  ("c_gap", f"{name}c_gap"), ("c_minus_tonnes", f"{name}_c_minus_tonnes"),
                                  ("interaction", f"{name}_interaction")]:
                line[f"median_{label}"] = float(rows[column].median())
                if group == "all pairs":
                    line[f"median_over_targets_{label}"] = float(rows.groupby("target")[column].median().median())
            line["share_interaction_above_0"] = float((rows[f"{name}_interaction"] > 0).mean())
            line["share_c_above_tonnes"] = float((rows[f"{name}_c_minus_tonnes"] > 0).mean())
            line["share_c_gap_at_least_0"] = float((rows[f"{name}c_gap"] >= 0).mean())
            line["share_tonnes_gap_at_least_0"] = float((rows[f"{name}_gap"] >= 0).mean())
            lines.append(line)
    # C. cosines against the home c head
    good = (cos.r_one_half >= GOOD_RELIABILITY) & (cos.r_home_half >= GOOD_RELIABILITY)
    for (setting, name), rows in cos.groupby(["setting", "picture"], sort=False):
        for cut, chosen in [("all", rows), (f"both r >= {GOOD_RELIABILITY}", rows[good.loc[rows.index]])]:
            for head in ["tonnes", "c"]:
                part = chosen[chosen["head"] == head]
                for column in ["cosine_half", "cosine_full"]:
                    lines.append({"block": "cosine", "group": f"{setting}, {cut}", "picture": name, "head": head,
                                  "statistic": column, **spread(part[column].to_numpy()),
                                  "median_r_one_half": float(part.r_one_half.median()) if len(part) else np.nan,
                                  "median_r_home_half": float(part.r_home_half.median()) if len(part) else np.nan})
            pair = chosen.pivot(index=["target", "source"], columns="head", values="cosine_half")
            if "c" in pair and "tonnes" in pair:
                both = pair.dropna()
                lines.append({"block": "cosine", "group": f"{setting}, {cut}", "picture": name, "head": "c vs tonnes",
                              "statistic": "cosine_half paired", "n": len(both),
                              "median": float((both.c - both.tonnes).median()) if len(both) else np.nan,
                              "share_c_above_tonnes": float((both.c > both.tonnes).mean()) if len(both) else np.nan})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    fields = data.load_fields()                       # open rows only: fold 0 and its 2 km ring are not in it
    y = fields.yield_t_ha.to_numpy()
    family = families(fields)
    half_a = village_halves(fields)
    plan = trainings(fields, family)
    print("families:", family)

    with threadpool_limits(4):
        inputs, centred = picture_inputs(fields)
        found = fit_everything(fields, y, inputs, centred, half_a, plan)
        pred = long_table(fields, found, family)

        OUT.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(OUT / "predictions.parquet", index=False)
        check, _ = check_06(pred)
        check.to_csv(OUT / "check_06.csv", index=False)
        print(check.to_string())
        if check.max_abs_difference.max() > 1e-9 or check.missing_in_06.sum() > 0:
            print("WARNING: the home or country heads do not match 06")

        points = point_ranks(pred)
        wide = matrix(points, fields, family)
        wide.to_csv(OUT / "matrix.csv", index=False)
        settings = settings_table(pred)
        settings.to_csv(OUT / "settings.csv", index=False)
        cos = cosines(found, fields)
        cos.to_csv(OUT / "cosines.csv", index=False)
        table = summary(settings, wide, cos)
        table.to_csv(OUT / "summary.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(settings[["target", "setting", "picture", "rank_tonnes", "rank_c", "rank_tonnes_home", "rank_c_home",
                    "interaction", "interaction_low", "interaction_high"]].round(3).to_string())
    print(table[table.block == "pooled"].dropna(axis=1, how="all").round(3).to_string())
    print(table[(table.block == "matrix") & ~table.group.str.contains("=")].dropna(axis=1, how="all")
          .round(3).to_string())
    print(table[table.block == "cosine"].dropna(axis=1, how="all").round(3).to_string())
