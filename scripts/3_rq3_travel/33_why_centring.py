"""33  Why does the village-centred stack keep the order of fields in a new country? Three checks of the math.

Pieces 31 and 32 show WHAT happens: in a held-out country the stack on the village-centred target orders the fields
of a village better than the stack on tonnes; in held-out villages the two are alike. This piece checks WHY.

The math (Section 4.7 and Appendix G of the paper) is for ONE linear head. The order inside a village depends only
on the slope b. Split the training data into a part inside villages (W) and a part between villages (B):
    head on tonnes   b_T = (W + B + a)^-1 (c_W + c_B)    learns from inside AND between villages
    centred head     b_C = (W + a)^-1 c_W                learns from inside villages only
At a common penalty, on the same rows and input scale, the between terms explain the slope difference.
The fitted heads below also change scaling, row eligibility or fitted penalty. Their results describe
the empirical recipe and cannot establish which part of the country shift caused the change.
The stack is a weighted sum of 8 heads, not one head, so the math is checked on each of the 8 heads of piece 31
(A1, M, P, GL, GB, OE, AE, TS). The heads on tonnes (T), z-score (Z) and centred (C) are read from piece 31.

The three checks (the three panels of the "why" figure in Appendix G):
    1. which side to centre: 2 more Ridge heads per input. Yc = the yield centred, the inputs as they are;
       Xc = the inputs centred, the yield in tonnes. The math says that centring ONE side already removes the
       between part c_B in the cross-product. The covariance term can still differ for Yc. Xc trains on
       all train rows (C only on cells of 3+), and Yc keeps the raw inputs. We check how close their
       rankings are to C after fitting the full recipes.
       Score: the rank inside villages; 2,000 re-draws of whole villages, seed [SEED, alphabetical place of the
       survey], the same draws for every head of a survey; pooled = the mean of the 9 surveys in each re-draw.
    2. where the inputs vary: the share of the spread of each input number between countries, between surveys,
       between villages and inside villages (and the same for the yield).
    3. place: can a linear classifier tell the country of a field from the raw input, and from the input centred
       in its village? (5 folds of whole villages, balanced accuracy; chance = 1 / 8 countries)

Two settings, as in piece 31: country (hold out one country) and village (folds 1-4 inside one survey, 2 km gap).
Writes results/33_why_centring/: predictions.parquet, pooled.csv, paired.csv, place_shares.csv, place_classifier.csv
With CROPYIELD_COUNTRY_INNER=country, use the matching results of 31, tune the new heads on held-out
source countries abroad and write to results/33_why_centring/country_inner/. Run 31 in that mode first.
Run from the repository folder:   python scripts/3_rq3_travel/33_why_centring.py      (about 25 minutes, 8 processes)
"""
import importlib.util
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from cropyield import data, features, models, scores, splits

OUT = Path("results/33_why_centring")
ALPHABET = sorted(data.SCORED)
FROM_31 = {"T": "", "Z": "z", "C": "c"}                   # arm here: the target letter of the head in piece 31
ARMS = ["T", "Z", "Yc", "Xc", "C"]
WORKERS, THREADS = 8, 2

spec = importlib.util.spec_from_file_location("piece31", "scripts/3_rq3_travel/31_targets.py")
piece31 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(piece31)                          # its splits, targets, centring and long table, as they are
PRED31 = piece31.OUT / "predictions.parquet"
if piece31.INNER == "country":
    OUT = OUT / "country_inner"


def one_input(name, df):
    """One of the 8 inputs of piece 31, as it is and centred in the cells (the same code as piece31.picture_inputs)."""
    if name in piece31.VECTORS:
        X = data.load_vectors(name, df.field_season_id)
    else:
        M = features.monthly_table(data.load_pictures())
        X = (features.season_table(M) if name == "A1" else M).reindex(df.field_season_id).to_numpy()
    return X, piece31.centre_in_cells(X, df.cell.to_numpy())


# ---------------------------------------------------------------- 1. which side to centre

def fit_arms(df, y, X, Xw, train, test, inner_rule=splits.inner_folds):
    """The 2 new Ridge heads of one split. X = the input as it is, Xw = centred in the cells. Gives {arm: p}."""
    targets = piece31.make_targets(df, y, train)
    _, tonnes = targets[""]
    large, centred = targets["c"]                         # the rows of C: cells with 3+ train fields
    return {"Yc": models.ridge(X, centred, large, test, inner_rule(df, large),
                               target_rule=partial(piece31.target_values, df, y, "c")),
            "Xc": models.ridge(Xw, tonnes, train, test, inner_rule(df, train))}


def all_fits(df, y, X, Xw):
    """Both settings, the same splits as piece 31, and the heads T, Z, C of piece 31 beside the new ones."""
    tables = []
    inner_rule = piece31.country_penalty_folds if piece31.INNER == "country" else splits.inner_folds
    for country in piece31.HELD:
        train, test = splits.country_split(df, country)
        found = fit_arms(df, y, X, Xw, train, test, inner_rule)
        tables.append(piece31.long_table(df, y, test, found, "country", country))
    for data_set in data.SCORED:
        here = (df.data_set == data_set).to_numpy()
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            train, test = train[here[train]], test[here[test]]
            tables.append(piece31.long_table(df, y, test, fit_arms(df, y, X, Xw, train, test), "village", k))
    pred = pd.concat(tables, ignore_index=True)
    return pred[pred.data_set.isin(data.SCORED)]


def heads_of_31(name):
    """T, Z, C of one input: the saved predictions of piece 31 (run "new")."""
    old = pd.read_parquet(PRED31, filters=[("run", "==", "new"), ("arm", "in", [name + k for k in FROM_31.values()])])
    letter = {name + kind: arm for arm, kind in FROM_31.items()}
    return old.assign(arm=old.arm.map(letter)).drop(columns="run")


def summary(values):
    """Point value, 95 % interval and two-sided p of one series of re-draws (re-draw 0 = the data)."""
    low, high = scores.interval(values)
    return {"value": float(values[0]), "low": low, "high": high, "p": scores.p_value(values)}


def rank_tables(pred):
    """pooled: the rank of each arm, mean of the 9 surveys. paired: each arm minus C, per survey and pooled."""
    pooled, paired = [], []
    for setting, part in pred.groupby("setting"):
        drawn = {}                                        # (survey, arm): the rank inside villages in each re-draw
        for data_set in data.SCORED:
            rows = part[part.data_set == data_set]
            wide = rows.pivot(index="field_season_id", columns="arm", values="p").sort_index()
            meta = rows.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
            W = scores.village_draws(meta.village.to_numpy(), seed=[scores.SEED, ALPHABET.index(data_set)])
            for arm in ARMS:
                drawn[(data_set, arm)] = scores.rank_inside_in_draws(meta.y.to_numpy(), wide[arm].to_numpy(),
                                                                     meta.cell.to_numpy(), W)
        for arm in ARMS:
            pooled.append({"setting": setting, "arm": arm,
                           **summary(np.mean([drawn[(d, arm)] for d in data.SCORED], axis=0))})
            if arm == "C":
                continue
            differences = [drawn[(d, arm)] - drawn[(d, "C")] for d in data.SCORED]
            for data_set, difference in zip(data.SCORED, differences):
                paired.append({"setting": setting, "data_set": data_set, "a": arm, "b": "C", **summary(difference)})
            paired.append({"setting": setting, "data_set": "pooled", "a": arm, "b": "C",
                           **summary(np.mean(differences, axis=0))})
    paired = pd.DataFrame(paired)
    for _, index in paired[paired.data_set != "pooled"].groupby(["setting", "a"]).groups.items():
        paired.loc[index, "p_holm"] = scores.holm(paired.loc[index, "p"].to_numpy(), len(data.SCORED))
    return pd.DataFrame(pooled), paired


# ---------------------------------------------------------------- 2. where the inputs vary

def variance_shares(values, df):
    """For each column: the share of its spread between countries, between surveys of one country, between
    village-seasons of one survey, and inside village-seasons (the four add up to 1). Gives the mean over columns."""
    values = np.where(np.isfinite(values), values, np.nanmedian(values, axis=0))
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    levels = [df.country_iso3.to_numpy(), df.data_set.to_numpy(), df.cell.to_numpy()]
    means = [np.column_stack([scores.cell_mean(column, level) for column in values.T]) for level in levels]
    parts = {"between countries": means[0], "between data sets": means[1] - means[0],
             "between villages": means[2] - means[1], "inside villages": values - means[2]}
    total = (values ** 2).sum(axis=0)
    return pd.DataFrame([{name: float(np.mean((part ** 2).sum(axis=0) / total)) for name, part in parts.items()}])


# ---------------------------------------------------------------- 3. place

def place_classifier(X, Xw, df):
    """Can the country be told from x? From x centred in its village? 5 folds of whole villages."""
    country = df.country_iso3.to_numpy()
    lines = []
    for name, values in [("as it is", X), ("centred in its village", Xw)]:
        guess = np.empty(len(country), dtype=object)
        for train, test in GroupKFold(5).split(values, country, df.village.to_numpy()):
            A, B = models.prepare(values[train], values[test])
            model = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
            guess[test] = model.fit(A, country[train]).predict(B)
        lines.append({"inputs": name, "balanced_accuracy": balanced_accuracy_score(country, guess),
                      "chance": 1.0 / len(set(country))})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- run

def input_job(name):
    """The three checks for one input."""
    with threadpool_limits(THREADS):
        fields = data.load_fields()
        y = fields.yield_t_ha.to_numpy()
        X, Xw = one_input(name, fields)
        pred = pd.concat([all_fits(fields, y, X, Xw), heads_of_31(name)], ignore_index=True)
        pooled, paired = rank_tables(pred)
        out = {"predictions": pred, "pooled": pooled, "paired": paired,
               "place_shares": variance_shares(X, fields).assign(of="input"),
               "place_classifier": place_classifier(X, Xw, fields)}
        if name == "GL":                                  # the yield, once, for the same panel
            out["place_shares"] = pd.concat([out["place_shares"], variance_shares(y[:, None], fields).assign(of="yield")])
    return name, {table: frame.assign(input=name) for table, frame in out.items()}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    found = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(input_job, name) for name in ["GB", "OE", "M", "TS", "P", "GL", "AE", "A1"]]
        for future in as_completed(futures):
            name, tables = future.result()
            for table, frame in tables.items():
                found.setdefault(table, []).append(frame)
            print(f"  done: {name}", flush=True)
    for table, frames in found.items():
        frame = pd.concat(frames, ignore_index=True)
        if table == "predictions":
            frame.to_parquet(OUT / "predictions.parquet", index=False)
        else:
            frame.to_csv(OUT / f"{table}.csv", index=False)
    pooled = pd.concat(found["pooled"], ignore_index=True)
    print(pooled[pooled.setting == "country"].pivot(index="input", columns="arm", values="value")[ARMS].round(3))
    print("done")
