"""33  Why does a village-centred head travel to a new country? Five tests on the Galileo-tiny vector (GL).

Background (pieces 31, 32, 36): abroad, a Ridge head on the yield minus its village-season mean, with its inputs
centred in the same cells (GLc), orders the fields of a village better than a head on tonnes (GL): 0.253 against
0.185, pooled over 9 data sets. At home the two are equal. Why?

The math (one linear head, p = x'b). The order inside a village depends only on x_w'b, where x_w = x minus its
village mean. Write the training scatter of x as W (inside villages) + B (between villages) and the yield as a
village part plus an inside part. Then
    tonnes head   b_T  = (W + B + a)^-1 (W b_W + B b_B)   a blend of the inside slope b_W and the between slope b_B
    centred head  b_C  = (W + a)^-1 W b_W                 the inside slope only
    x centred,    b_Xc = (W + a)^-1 W b_W   = b_C         centring x alone is enough: a village-constant yield part
      y in tonnes                                          has no product with x_w
    y centred,    b_Yc = (W + B + a)^-1 W b_W             the right signal, but squeezed by B: a bent direction
      x as it is
    Mundlak       [x_w, village mean of x] in one head: it can learn b_W and b_B apart; the order uses b_W only
So the prediction: Xc and Mundlak about equal to C; Yc between T and C; z (a scale per data set) a little above T.
When the pool mixes surveys from many countries, B is large and b_B points elsewhere (the level of a country is not
the order of its fields), so the tonnes head bends away from b_W. That is the "why" to test.
Result (2 Dec 2026): abroad T 0.185, Z 0.211, and C, Yc, Xc, Xc3, MU all 0.249-0.253; at home all 0.21-0.23. So Yc
bends far less than predicted (cos to C 0.97): what does the harm is the between cross-product B b_B in the
numerator, and centring EITHER side (the yield or the inputs) removes it. The denominator matters little here.

Tests:
    1. 2x2   7 Ridge heads on GL: T (tonnes), Z (z-score per data set), C (=GLc), Yc, Xc, Xc3 (Xc on the rows of C:
             cells of 3+ train fields), MU (Mundlak). Two settings as in piece 31: home (village folds 1-4 inside a data
             set, 2 km gap) and abroad (hold out one country). Check: T, Z, C must give piece 31's GL, GLz, GLc (1e-9).
             Scores: the rank inside villages; 2,000 re-draws of villages, seed [SEED, alphabetical place of the
             data set], the same draws for every head of a data set; pooled = the mean over the 9 data sets in each
             re-draw; paired a - T and a - C.
    2. bend  for each head and data set: cos = the correlation of its inside-village predictions with those of C
             (over the fields in cells of 3+). The math says the rank follows cos (21 checked it for T only).
    3. place how much of each GL number varies between countries, between data sets, between villages, inside
             villages; and can a simple classifier tell the country from x, and from x centred in its village?
             (5 folds of whole villages, balanced accuracy; chance = 1 / number of countries)
    4. every score abroad and at home, from piece 31's saved predictions (A1, M, GL x tonnes, z, c): Pearson r of the
             yield, Spearman of the yield, the rank between villages, the rank inside villages. Which skill travels?
             500 re-draws of villages for these four (point values are exact).
    5. visits the lists per village-season of 5+ fields (rules: visit_rules.py) of GL, GLz and GLc abroad: the share of
             the weakest fifth found with a fifth of the visits, pooled over the 9 data sets, paired GLc - GL.

Writes results/33_why_centring/: predictions.parquet, reproduce.csv, ranks.csv, pooled.csv, paired.csv, bend.csv,
place_shares.csv, place_classifier.csv, every_score.csv, visits.csv, and cache/ (inputs for piece 37)
Run from the repository folder:   python scripts/3_rq3_travel/33_why_centring.py      (about 30 minutes)
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from cropyield import data, models, scores, splits

OUT = Path("results/33_why_centring")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]
ALPHABET = sorted(data.SCORED)
ARMS = ["T", "Z", "C", "Yc", "Xc", "Xc3", "MU"]
SETTINGS = {"village": "home", "country": "abroad"}
FEW_DRAWS = 500


def load_module(name, path):
    """Load a script as a module (its name starts with a number)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


piece31 = load_module("piece31", "scripts/3_rq3_travel/31_targets.py")   # its inputs and targets, as they are
visit_rules = load_module("visit_rules", "scripts/4_rq4_use/visit_rules.py")       # the visit rules, as they are


# ---------------------------------------------------------------- 1. the seven heads

def fit_arms(df, y, X, Xw, train, test):
    """The 7 Ridge heads of one split. X = GL as it is, Xw = GL centred in the cells. Gives {arm: p}."""
    targets = piece31.make_targets(df, y, train)
    _, tonnes = targets[""]
    _, z = targets["z"]
    large, centred = targets["c"]
    inner_all, inner_large = splits.inner_folds(df, train), splits.inner_folds(df, large)
    mundlak = np.hstack([Xw, X - Xw])                     # inside part and village mean of x, side by side
    return {"T": models.ridge(X, tonnes, train, test, inner_all),
            "Z": models.ridge(X, z, train, test, inner_all),
            "C": models.ridge(Xw, centred, large, test, inner_large),
            "Yc": models.ridge(X, centred, large, test, inner_large),
            "Xc": models.ridge(Xw, tonnes, train, test, inner_all),
            "Xc3": models.ridge(Xw, tonnes, large, test, inner_large),
            "MU": models.ridge(mundlak, tonnes, train, test, inner_all)}


def all_fits(df, y, X, Xw):
    """Both settings, as in piece 31: abroad = hold out one country; home = village folds inside each data set."""
    tables = []
    for country in HELD:
        train, test = splits.country_split(df, country)
        tables.append(piece31.long_table(df, y, test, fit_arms(df, y, X, Xw, train, test), "country", country))
        print(f"  abroad: {country} done", flush=True)
    for data_set in data.SCORED:
        here = (df.data_set == data_set).to_numpy()
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            train, test = train[here[train]], test[here[test]]
            tables.append(piece31.long_table(df, y, test, fit_arms(df, y, X, Xw, train, test), "village", k))
        print(f"  home: {data_set} done", flush=True)
    pred = pd.concat(tables, ignore_index=True)
    return pred[pred.data_set.isin(data.SCORED)]


def reproduce(pred):
    """T, Z, C must give piece 31's GL, GLz, GLc in both settings."""
    old = pd.read_parquet("results/31_targets/predictions.parquet")
    old = old[(old.run == "new") & old.arm.isin(["GL", "GLz", "GLc"])]
    old = old.assign(arm=old.arm.map({"GL": "T", "GLz": "Z", "GLc": "C"}))
    both = pred.merge(old[["setting", "field_season_id", "arm", "p"]], on=["setting", "field_season_id", "arm"],
                      suffixes=("", "_31"))
    return (both.assign(gap=(both.p - both.p_31).abs()).groupby(["setting", "arm"])
            .agg(rows=("gap", "size"), largest_gap=("gap", "max")).reset_index())


# ---------------------------------------------------------------- scores with paired re-draws

def rank_draws(pred, setting, arms):
    """{(data set, arm): the rank inside villages in each re-draw}; all heads of a data set share the draws."""
    out = {}
    for data_set in data.SCORED:
        part = pred[(pred.setting == setting) & (pred.data_set == data_set)]
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        W = scores.village_draws(meta.village.to_numpy(), seed=[scores.SEED, ALPHABET.index(data_set)])
        for arm in arms:
            out[(data_set, arm)] = scores.rank_inside_in_draws(meta.y.to_numpy(), wide[arm].to_numpy(),
                                                               meta.cell.to_numpy(), W)
    return out


def summary(values):
    """Point value, 95 % interval and two-sided p of one series of re-draws (re-draw 0 = the data)."""
    low, high = scores.interval(values)
    return {"value": float(values[0]), "low": low, "high": high, "p": scores.p_value(values)}


def rank_tables(pred, arms, setting_names=SETTINGS):
    """ranks (per data set), pooled (the mean over the 9 data sets in each re-draw) and paired (a - T, a - C)."""
    ranks, pooled, paired = [], [], []
    for setting in setting_names:
        drawn = rank_draws(pred, setting, arms)
        for arm in arms:
            for data_set in data.SCORED:
                ranks.append({"setting": setting, "data_set": data_set, "arm": arm, **summary(drawn[(data_set, arm)])})
            pooled.append({"setting": setting, "arm": arm,
                           **summary(np.mean([drawn[(d, arm)] for d in data.SCORED], axis=0))})
            for base in ["T", "C"]:
                if arm == base:
                    continue
                differences = [drawn[(d, arm)] - drawn[(d, base)] for d in data.SCORED]
                for data_set, difference in zip(data.SCORED, differences):
                    paired.append({"setting": setting, "data_set": data_set, "a": arm, "b": base,
                                   **summary(difference)})
                paired.append({"setting": setting, "data_set": "pooled", "a": arm, "b": base,
                               **summary(np.mean(differences, axis=0))})
    paired = pd.DataFrame(paired)
    for _, index in paired[paired.data_set != "pooled"].groupby(["setting", "a", "b"]).groups.items():
        paired.loc[index, "p_holm"] = scores.holm(paired.loc[index, "p"].to_numpy(), len(data.SCORED))
    return pd.DataFrame(ranks), pd.DataFrame(pooled), paired


# ---------------------------------------------------------------- 2. bend

def bend(pred, arms):
    """cos = correlation of the inside-village predictions of each head with those of C (cells of 3+)."""
    lines = []
    for (setting, data_set), part in pred.groupby(["setting", "data_set"]):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        cells = meta.cell.to_numpy()
        big = scores.cell_size(cells) >= scores.MIN_CELL
        inside = {arm: scores.centred(wide[arm].to_numpy()[big], cells[big]) for arm in arms}
        y_inside = scores.centred(meta.y.to_numpy()[big], cells[big])
        for arm in arms:
            lines.append({"setting": setting, "data_set": data_set, "arm": arm,
                          "cos_to_C": float(np.corrcoef(inside[arm], inside["C"])[0, 1]),
                          "rank_inside": scores.spearman(y_inside, inside[arm])})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 3. place

def variance_shares(values, df):
    """For each column: the share of its spread between countries, between data sets of one country, between
    villages-seasons of one data set, and inside village-seasons (the four add up to 1)."""
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    levels = [df.country_iso3.to_numpy(), df.data_set.to_numpy(), df.cell.to_numpy()]
    means = [np.column_stack([scores.cell_mean(column, level) for column in values.T]) for level in levels]
    total = (values ** 2).sum(axis=0)
    parts = {"between countries": (means[0] ** 2).sum(axis=0),
             "between data sets": ((means[1] - means[0]) ** 2).sum(axis=0),
             "between villages": ((means[2] - means[1]) ** 2).sum(axis=0),
             "inside villages": ((values - means[2]) ** 2).sum(axis=0)}
    return pd.DataFrame({name: part / total for name, part in parts.items()})


def place_classifier(X, Xw, df):
    """Can the country be told from x? From x centred in its village? 5 folds of whole villages."""
    country = df.country_iso3.to_numpy()
    lines = []
    for name, values in [("GL as it is", X), ("GL centred in its village", Xw)]:
        guess = np.empty(len(country), dtype=object)
        for train, test in GroupKFold(5).split(values, country, df.village.to_numpy()):
            A, B = models.prepare(values[train], values[test])
            model = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
            guess[test] = model.fit(A, country[train]).predict(B)
        lines.append({"inputs": name, "balanced_accuracy": balanced_accuracy_score(country, guess),
                      "chance": 1.0 / len(set(country))})
    return pd.DataFrame(lines)


def prediction_shares(pred):
    """How much of each head's predictions (and of the yield) varies between village-seasons, abroad."""
    lines = []
    for (data_set, arm), part in pred[pred.setting == "country"].groupby(["data_set", "arm"]):
        cells = part.cell.to_numpy()
        for name, values in [("yield", part.y.to_numpy()), ("prediction", part.p.to_numpy())]:
            mean = scores.cell_mean(values, cells)
            total = ((values - values.mean()) ** 2).sum()
            lines.append({"data_set": data_set, "arm": arm, "of": name,
                          "between_share": float(((mean - values.mean()) ** 2).sum() / total) if total > 0 else np.nan})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 4. every score

def weighted_pearson(a, b, w):
    """Pearson r of a and b, each row counted w times."""
    n = w.sum()
    ma, mb = (w @ a) / n, (w @ b) / n
    cov = w @ ((a - ma) * (b - mb))
    return cov / np.sqrt((w @ (a - ma) ** 2) * (w @ (b - mb) ** 2))


def every_score_draws(y, p, cells, villages, seed):
    """Pearson r, Spearman, rank between villages and rank inside villages, each in FEW_DRAWS re-draws."""
    W = scores.village_draws(villages, FEW_DRAWS, seed=seed)
    times = W.astype(int)
    table = pd.DataFrame({"cell": cells, "village": villages, "y": y, "p": p})
    cell_tab = table.groupby("cell", sort=True).agg(village=("village", "first"), y=("y", "mean"), p=("p", "mean"))
    Wc = scores.village_draws(cell_tab.village.to_numpy(), FEW_DRAWS, seed=seed).astype(int)
    flat = np.ptp(p) < 1e-9
    return {"pearson": np.full(len(W), np.nan) if flat else np.array([weighted_pearson(y, p, w) for w in W]),
            "spearman": np.array([scores.spearman(np.repeat(y, t), np.repeat(p, t)) for t in times]),
            "rank_between": np.array([scores.spearman(np.repeat(cell_tab.y.to_numpy(), t),
                                                      np.repeat(cell_tab.p.to_numpy(), t)) for t in Wc]),
            "rank_inside": scores.rank_inside_in_draws(y, p, cells, W)}


def every_score(old):
    """Every score of the 9 heads of piece 31, home and abroad, pooled over the 9 data sets."""
    drawn = {}
    for (setting, arm, data_set), part in old.groupby(["setting", "arm", "data_set"]):
        part = part.sort_values("field_season_id")
        drawn[(setting, arm, data_set)] = every_score_draws(
            part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy(), part.village.to_numpy(),
            seed=[scores.SEED, ALPHABET.index(data_set)])
        print(f"  every score: {setting} {arm} {data_set}", flush=True)
    lines = []
    for setting in SETTINGS:
        for arm in sorted(old.arm.unique()):
            for score in ["pearson", "spearman", "rank_between", "rank_inside"]:
                values = np.vstack([drawn[(setting, arm, d)][score] for d in data.SCORED])
                if arm.endswith("c") and score != "rank_inside":
                    continue                               # a centred head has no level and no village order
                lines.append({"setting": setting, "arm": arm, "score": score,
                              **summary(np.nanmean(values, axis=0))})
            if setting == "country":
                for score in ["pearson", "spearman", "rank_between", "rank_inside"]:
                    if arm.endswith("c") and score != "rank_inside":
                        continue
                    difference = np.vstack([drawn[("country", arm, d)][score] - drawn[("village", arm, d)][score]
                                            for d in data.SCORED])
                    lines.append({"setting": "abroad - home", "arm": arm, "score": score,
                                  **summary(np.nanmean(difference, axis=0))})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 5. visits

def seeded_counts(place):
    """village_counts of visit_rules.py, but with the seed [SEED, alphabetical place of the data set]: it has one seed
    for every data set, so the re-draws of the 9 data sets would move together in the pooled mean."""
    def village_counts(villages):
        names, code = np.unique(villages, return_inverse=True)
        return code, scores.village_draws(names, seed=[scores.SEED, place])
    return village_counts


def visits(old):
    """The weakest fifth found by lists per village-season (visit_rules.py), abroad, for GL, GLz and GLc."""
    found = {}
    for data_set in data.SCORED:
        visit_rules.village_counts = seeded_counts(ALPHABET.index(data_set))
        part = old[(old.setting == "country") & (old.data_set == data_set)]
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        for arm in ["GL", "GLz", "GLc"]:
            values, chance = visit_rules.found_inside(meta.y.to_numpy(), wide[arm].to_numpy(), meta.cell.to_numpy(),
                                                  meta.village.to_numpy())
            j = visit_rules.VISITS.index(0.2)
            found[(data_set, arm)] = values[j]
            found[(data_set, "chance")] = chance[j]
    lines = []
    for arm in ["GL", "GLz", "GLc", "chance"]:
        for data_set in data.SCORED:
            lines.append({"data_set": data_set, "arm": arm, **summary(found[(data_set, arm)])})
        lines.append({"data_set": "pooled", "arm": arm,
                      **summary(np.mean([found[(d, arm)] for d in data.SCORED], axis=0))})
    for a, b in [("GLc", "GL"), ("GLc", "GLz"), ("GLc", "chance"), ("GL", "chance")]:
        lines.append({"data_set": "pooled", "arm": f"{a} - {b}",
                      **summary(np.mean([found[(d, a)] - found[(d, b)] for d in data.SCORED], axis=0))})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- run

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cache").mkdir(exist_ok=True)
    fields = data.load_fields()
    y = fields.yield_t_ha.to_numpy()
    with threadpool_limits(8):
        X = data.load_vectors("GL", fields.field_season_id)
        Xw = piece31.centre_in_cells(X, fields.cell.to_numpy())
        fields.to_parquet(OUT / "cache" / "fields.parquet", index=False)
        np.savez_compressed(OUT / "cache" / "gl.npz", X=X, Xw=Xw)

        print("1. the seven heads")
        pred = all_fits(fields, y, X, Xw)
        pred.to_parquet(OUT / "predictions.parquet", index=False)
        check = reproduce(pred)
        check.to_csv(OUT / "reproduce.csv", index=False)
        print(check.to_string())
        ranks, pooled, paired = rank_tables(pred, ARMS)
        ranks.to_csv(OUT / "ranks.csv", index=False)
        pooled.to_csv(OUT / "pooled.csv", index=False)
        paired.to_csv(OUT / "paired.csv", index=False)
        print(pooled.round(3).to_string())

        print("2. bend")
        bend(pred, ARMS).to_csv(OUT / "bend.csv", index=False)

        print("3. place")
        shares = variance_shares(np.where(np.isfinite(X), X, np.nanmedian(X, axis=0)), fields)
        shares.insert(0, "column", [f"GL{i}" for i in range(X.shape[1])])
        y_share = variance_shares(y[:, None], fields).assign(column="yield")
        pd.concat([shares, y_share[shares.columns]]).to_csv(OUT / "place_shares.csv", index=False)
        place_classifier(X, Xw, fields).to_csv(OUT / "place_classifier.csv", index=False)
        prediction_shares(pred).to_csv(OUT / "prediction_shares.csv", index=False)

        print("4. every score")
        old = pd.read_parquet("results/31_targets/predictions.parquet",
                              columns=["run", "setting", "data_set", "arm", "field_season_id", "y", "p", "cell",
                                       "village"])
        old = old[(old.run == "new") & old.arm.isin([i + t for i in ["A1", "M", "GL"] for t in ["", "z", "c"]])]
        every_score(old).to_csv(OUT / "every_score.csv", index=False)

        print("5. visits")
        visits(old).to_csv(OUT / "visits.csv", index=False)
    print("done")
