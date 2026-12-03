"""14  Semi-synthetic null and alternative: can the 06 pipeline alone make "c beats tonnes abroad"?

RQ (a test of the advisor's theory, "within-slope invariance"): inside a village the relation between
the pictures and the yield is the same in every country. Then a head on c (the yield minus its
village-season mean) that is trained abroad keeps the skill of a head trained at home, and a head on
tonnes loses skill abroad, because the slopes between villages and between countries enter its weights.
In 06 (rank inside villages) GLc gains abroad and GL loses: the interaction
    (c - tonnes) abroad - (c - tonnes) at home
is about +0.06 (the mean over the 9 data sets) for A1, M and GL.
Can the pipeline (fill, clip, scale, the penalty, the cells of 3+) make this gap by itself?

The test: simulated yields on the REAL inputs (A1 and GL) and the REAL villages, data sets and
countries; then the EXACT 06 pipeline: its two settings (country = abroad, village = at home), its heads
on tonnes / z / c, its Ridge (models.ridge, its prepare and its penalty choice), its metric.

The world, for one input:
    x~         the input as a Ridge sees it, made once over all open fields (models.prepare on all rows)
    beta       a Ridge fit of the real yield on x~, both centred in the cells (cells of 3+ fields, all
               open fields together), scaled so that s = x~ beta has spread 1 inside the cells
    y          = a_country + a_cell + s + e
    e          noise, its spread per data set, so that s explains R2_INSIDE = 10 % of the spread of y
               inside the cells of each data set
    a_cell     spread per data set as in the real yields: (between cells) / (inside cells)
    a_country  spread as in the real yields: (between countries) / (inside cells)
The scenarios (20 repeats each; repeat r uses the same random numbers in every scenario):
    N0   a_cell and a_country at random, not tied to x; beta the same everywhere
         -> theory: c and tonnes equally good abroad; a gap here is made by the pipeline, not the world
    N1   half the spread of a_cell is gamma'(cell mean of x~), half the spread of a_country is
         kappa'(country mean of x~); gamma and kappa are random directions (new ones in each repeat)
         -> theory: tonnes loses abroad, c does not
    N2   as N1, and each country has its own slope beta_k = sqrt(1 - H) beta + sqrt(H) delta_k (H = 0.5,
         delta_k a random direction with spread 1 inside the cells)
         -> theory: c abroad loses its advantage
    side scenarios, to take N1 and N2 apart: N1g (gamma only), N1k (kappa only), N0h (N0 with beta_k)

Steps:
    1. inputs:  A1 and GL, as they are and centred in the cells (as 06)
    2. world:   x~, beta, the spreads of the real yields
    3. yields:  column 0 = the real yields (the check), then 6 scenarios x 20 repeats
    4. fit:     the 06 pipeline on all columns at once: a Ridge with many targets (the same prepare and
                SVD as models.ridge; the penalty is chosen for each column on its own)
    5. checks:  column 0 must give 06's predictions and ranks.csv (to 1e-9); on two folds the many-target
                Ridge must give models.ridge for simulated columns
    6. scores:  the rank inside villages per scenario, repeat, setting, data set and head; the true signal
                (the best a head can do); summaries over the repeats; the interaction

Writes results/14_semi_synthetic/: reproduce.csv, ridge_check.csv, world.csv, truth.csv, ranks.csv,
summary.csv, interaction.csv, interaction_summary.csv
Run from the repository folder:   python experiments/14_semi_synthetic.py      (about 30 minutes, 4 processes at the end)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, features, models, scores, splits

OUT = Path("results/14_semi_synthetic")
OLD = Path("results/06_targets")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train (as 06)
PICTURES = ["A1", "GL"]
TARGETS = ["", "z", "c"]
HEAD_NAMES = {"": "tonnes", "z": "z", "c": "c"}
SCENARIOS = {"N0": (False, False, False),                  # (gamma, kappa, an own slope per country)
             "N1": (True, True, False),
             "N2": (True, True, True),
             "N1g": (True, False, False),
             "N1k": (False, True, False),
             "N0h": (False, False, True)}
REPEATS = 20
R2_INSIDE = 0.10            # the share of the spread inside cells that the true signal explains
SHARE = 0.5                 # the share of the level spread that comes from x (gamma, kappa)
H = 0.5                     # the share of a country's own slope in beta_k
SEED = 20261029
CHECK_FOLDS = [("village", ("malawi_2023", 1)), ("country", "RWA")]
CHECK_COLUMNS = [0, 1, 1 + REPEATS, 1 + 2 * REPEATS]       # real, N0 / N1 / N2 repeat 0


# ---------------------------------------------------------------- 1. inputs

def centre_in_cells(X, cell):
    """Each column minus its mean in the cell, rounded to 9 decimals (as 06_targets.py)."""
    code, names = pd.factorize(cell)
    there = np.isfinite(X)
    total, count = np.zeros((len(names), X.shape[1])), np.zeros((len(names), X.shape[1]))
    np.add.at(total, code, np.where(there, X, 0.0))
    np.add.at(count, code, there)
    with np.errstate(invalid="ignore"):
        return np.round(X - (total / count)[code], 9)


def picture_inputs(df):
    """A1 and GL, one row per field of df: as they are, and centred in the cells (as 06_targets.py)."""
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    ids = df.field_season_id
    inputs = {"A1": A1.reindex(ids).to_numpy(), "GL": data.load_vectors("GL", ids)}
    centred = {name: centre_in_cells(X, df.cell.to_numpy()) for name, X in inputs.items()}
    return inputs, centred


# ---------------------------------------------------------------- 2. world

def groups(df):
    """The group number of each field: cell, country, data set; and the fields in cells of 3+."""
    return {"cell": pd.factorize(df.cell)[0], "country": pd.factorize(df.country_iso3)[0],
            "data_set": pd.factorize(df.data_set)[0], "big": scores.cell_size(df.cell.to_numpy()) >= scores.MIN_CELL}


def group_means(X, code):
    """The mean of each column in each group (one row per group number)."""
    return pd.DataFrame(X).groupby(code).mean().to_numpy()


def inside(v, g, rows=None):
    """The mean square of v minus its cell mean, over the fields in cells of 3+ (of `rows` only, when given)."""
    left = (v - scores.cell_mean(v, g["cell"])) ** 2
    keep = g["big"] if rows is None else g["big"] & rows
    return float(left[keep].mean())


def real_spreads(df, y, g):
    """From the real yields: (between cells) / (inside cells) per data set, and (between countries) / (inside cells)."""
    ratio = {}
    for name, rows in df.groupby("data_set").indices.items():
        here = np.zeros(len(df), dtype=bool)
        here[rows] = True
        ratio[name] = float(np.var(scores.cell_mean(y, g["cell"])[rows]) / inside(y, g, here))
    country_mean = pd.Series(y).groupby(g["country"]).transform("mean").to_numpy()
    return ratio, float(np.var(country_mean) / inside(y, g))


def ridge_coefficients(X, y, alphas):
    """Ridge coefficients with no constant (X and y are centred), one column per penalty."""
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    Uty = U.T @ y
    return np.column_stack([Vt.T @ (d / (d ** 2 + alpha) * Uty) for alpha in alphas])


def within_beta(df, Xt, y, g):
    """beta: Ridge of the real yield on x~, both centred in the cells (cells of 3+); the penalty from the inner village folds."""
    Xc = Xt - group_means(Xt, g["cell"])[g["cell"]]
    yc = y - scores.cell_mean(y, g["cell"])
    rows = np.flatnonzero(g["big"])
    error = np.zeros(len(models.ALPHAS))
    for inner_train, inner_test in splits.inner_folds(df, rows):
        B = ridge_coefficients(Xc[inner_train], yc[inner_train], models.ALPHAS)
        error += ((Xc[inner_test] @ B - yc[inner_test][:, None]) ** 2).mean(axis=0)
    alpha = models.ALPHAS[np.argmin(error)]
    return ridge_coefficients(Xc[rows], yc[rows], [alpha])[:, 0], float(alpha)


def make_world(df, X, y, g, spreads):
    """The fixed part of the world of one input: x~, beta, the group means of x~ and the level spreads."""
    Xt = models.prepare(X, X)[0]
    beta, alpha = within_beta(df, Xt, y, g)
    s = Xt @ beta
    real_corr = np.corrcoef(s[g["big"]] - scores.cell_mean(s, g["cell"])[g["big"]],
                            y[g["big"]] - scores.cell_mean(y, g["cell"])[g["big"]])[0, 1]
    beta = beta / np.sqrt(inside(s, g))
    s = Xt @ beta
    ratio, country_ratio = spreads
    data_sets = pd.factorize(df.data_set)[1]
    inside_y = np.array([inside(s, g, g["data_set"] == i) / R2_INSIDE for i in range(len(data_sets))])
    level = (np.array([ratio[name] for name in data_sets]) * inside_y)[g["data_set"]]     # per field
    pooled_inside = float(np.average(inside_y[g["data_set"]][g["big"]]))
    return {"Xt": Xt, "beta": beta, "alpha": alpha, "real_corr": float(real_corr),
            "cell_x": group_means(Xt, g["cell"]), "country_x": group_means(Xt, g["country"]),
            "level": level, "country_level": country_ratio * pooled_inside}


# ---------------------------------------------------------------- 3. yields

def draws(seed, n, n_cells, n_countries, p):
    """The random numbers of one repeat (the same in every scenario)."""
    rng = np.random.default_rng(seed)
    return {"e": rng.standard_normal(n), "cell": rng.standard_normal(n_cells),
            "country": rng.standard_normal(n_countries), "gamma": rng.standard_normal(p),
            "kappa": rng.standard_normal(p), "delta": rng.standard_normal((n_countries, p))}


def own_slopes(world, g, delta):
    """s with an own slope for each country: x~ (sqrt(1 - H) beta + sqrt(H) delta_k), delta_k with spread 1 inside cells."""
    Xt = world["Xt"]
    D = Xt @ delta.T                                            # (n, countries)
    D = D / np.sqrt([inside(D[:, k], g) for k in range(D.shape[1])])
    S = np.sqrt(1 - H) * (Xt @ world["beta"])[:, None] + np.sqrt(H) * D
    return S[np.arange(len(Xt)), g["country"]]


def simulate(world, g, flags, draw):
    """One column of simulated yields y, its true signal s, and a few facts of this world."""
    with_gamma, with_kappa, own = flags
    Xt, level, country_level = world["Xt"], world["level"], world["country_level"]
    s = own_slopes(world, g, draw["delta"]) if own else Xt @ world["beta"]
    noise = np.array([inside(s, g, g["data_set"] == i) for i in range(g["data_set"].max() + 1)])
    e = draw["e"] * np.sqrt(noise * (1 / R2_INSIDE - 1))[g["data_set"]]
    facts = {"gamma_inside": 0.0, "kappa_inside": 0.0}
    if with_gamma:
        t = (world["cell_x"] @ draw["gamma"])[g["cell"]]
        spread = np.mean((t - pd.Series(t).groupby(g["data_set"]).transform("mean").to_numpy()) ** 2)
        scale = np.sqrt(SHARE * level.mean() / spread)
        a_cell = scale * t + draw["cell"][g["cell"]] * np.sqrt((1 - SHARE) * level)
        facts["gamma_inside"] = inside(Xt @ (scale * draw["gamma"]), g) / inside(s, g)
    else:
        a_cell = draw["cell"][g["cell"]] * np.sqrt(level)
    if with_kappa:
        t = (world["country_x"] @ draw["kappa"])[g["country"]]
        scale = np.sqrt(SHARE * country_level / np.var(t))
        a_country = scale * t + draw["country"][g["country"]] * np.sqrt((1 - SHARE) * country_level)
        facts["kappa_inside"] = inside(Xt @ (scale * draw["kappa"]), g) / inside(s, g)
    else:
        a_country = draw["country"][g["country"]] * np.sqrt(country_level)
    y = a_country + a_cell + s + e
    s_beta = Xt @ world["beta"]
    facts["slope_corr"] = float(np.corrcoef(s[g["big"]] - scores.cell_mean(s, g["cell"])[g["big"]],
                                            s_beta[g["big"]] - scores.cell_mean(s_beta, g["cell"])[g["big"]])[0, 1])
    facts["r2_inside"] = 1 - inside(y - s, g) / inside(y, g)
    between = np.var(scores.cell_mean(y, g["cell"]) - pd.Series(y).groupby(g["data_set"]).transform("mean").to_numpy())
    facts["between_share"] = between / (between + inside(y, g))
    return y, s, facts


def all_yields(df, world, g, input_index, y_real):
    """Column 0 = the real yields; then each scenario x repeat. Gives Y, S (the true signal) and the columns."""
    columns, Y, S, lines = [("real", 0)], [y_real], [np.full(len(y_real), np.nan)], []
    n_cells, n_countries, p = g["cell"].max() + 1, g["country"].max() + 1, world["Xt"].shape[1]
    repeat_draws = [draws([SEED, 14, input_index, r], len(df), n_cells, n_countries, p) for r in range(REPEATS)]
    for scenario, flags in SCENARIOS.items():
        for r in range(REPEATS):
            y, s, facts = simulate(world, g, flags, repeat_draws[r])
            columns.append((scenario, r))
            Y.append(y)
            S.append(s)
            lines.append({"scenario": scenario, "repeat": r, **facts})
    return np.column_stack(Y), np.column_stack(S), columns, pd.DataFrame(lines)


# ---------------------------------------------------------------- 4. fit

def make_targets_many(df, Y, train):
    """06's three targets (make_targets in 06_targets.py, the same sums) for each column of Y.
    Gives {kind: (the rows that train, an (n, columns) table, empty outside these rows)}."""
    tonnes = np.full(Y.shape, np.nan)
    tonnes[train] = Y[train]
    z = np.full(Y.shape, np.nan)
    data_set = df.data_set.to_numpy()
    for name in np.unique(data_set[train]):                    # each data set on its own scale
        rows = train[data_set[train] == name]
        for j in range(Y.shape[1]):
            y = Y[rows, j]
            z[rows, j] = (y - y.mean()) / (y.std() or 1.0)
    cell = df.cell.to_numpy()
    large = train[scores.cell_size(cell[train]) >= scores.MIN_CELL]    # cells with 3 or more train fields
    code = pd.factorize(cell[large])[0]           # the cells as numbers: the same groups and the same sums, faster
    centred = np.full(Y.shape, np.nan)
    for j in range(Y.shape[1]):
        centred[large, j] = scores.centred(Y[large, j], code)
    return {"": (train, tonnes), "z": (train, z), "c": (large, centred)}


def ridge_predict_many(X_train, T_train, X_test, alphas):
    """As models.ridge_predict, for each column of T_train at once: one (n_test, columns) table per penalty."""
    X_train, X_test = models.prepare(X_train, X_test)
    mean = T_train.mean(axis=0)
    U, d, Vt = np.linalg.svd(X_train, full_matrices=False)
    Uty = U.T @ (T_train - mean)
    for alpha in alphas:
        yield X_test @ (Vt.T @ ((d / (d ** 2 + alpha))[:, None] * Uty)) + mean


def ridge_many(X, T, train, test, inner_folds, alphas=models.ALPHAS):
    """As models.ridge, for each column of T: the penalty of each column is chosen on the inner folds on its own."""
    error = np.zeros((len(alphas), T.shape[1]))
    for inner_train, inner_test in inner_folds:
        for i, p in enumerate(ridge_predict_many(X[inner_train], T[inner_train], X[inner_test], alphas)):
            error[i] += ((p - T[inner_test]) ** 2).mean(axis=0)
    best = np.argmin(error, axis=0)
    used = np.unique(best)
    out = np.empty((len(test), T.shape[1]))
    for i, p in zip(used, ridge_predict_many(X[train], T[train], X[test], alphas[used])):
        out[:, best == i] = p[:, best == i]
    return out


def fit_fold(df, Y, X, Xc, train, test):
    """The heads tonnes, z and c of one input, fitted on `train`, for every column of Y: {kind: (n_test, columns)}."""
    targets = make_targets_many(df, Y, train)
    k = Y.shape[1]
    both = ridge_many(X, np.hstack([targets[""][1], targets["z"][1]]), train, test, splits.inner_folds(df, train))
    large, centred = targets["c"]
    return {"": both[:, :k], "z": both[:, k:],
            "c": ridge_many(Xc, centred, large, test, splits.inner_folds(df, large))}, targets


def ridge_check(df, X, Xc, targets, test, preds, setting, fold, name):
    """models.ridge, one column at a time, against the many-target Ridge (CHECK_COLUMNS, each head)."""
    lines = []
    for kind in TARGETS:
        rows, T = targets[kind]
        table = Xc if kind == "c" else X
        for j in CHECK_COLUMNS:
            p = models.ridge(table, T[:, j], rows, test, splits.inner_folds(df, rows))
            lines.append({"input": name, "setting": setting, "fold": str(fold), "head": HEAD_NAMES[kind],
                          "column": j, "largest_gap": float(np.max(np.abs(p - preds[kind][:, j])))})
    return lines


# ---------------------------------------------------------------- 5-6. scores

def rank_lines(df, Y, rows, preds, setting, name, columns):
    """The rank inside villages (06's metric) of each head and column, for each data set among the fields `rows`."""
    lines = []
    data_set = df.data_set.to_numpy()[rows]
    for ds in sorted(set(data_set)):
        here = np.flatnonzero(data_set == ds)
        here = here[np.argsort(df.field_season_id.to_numpy()[rows[here]], kind="stable")]   # as scores.rank_table
        cells = pd.factorize(df.cell.to_numpy()[rows[here]])[0]
        for j, (scenario, r) in enumerate(columns):
            y = Y[rows[here], j]
            for kind in TARGETS:
                lines.append({"input": name, "scenario": scenario, "repeat": r, "setting": setting, "data_set": ds,
                              "head": HEAD_NAMES[kind], "arm": name + kind,
                              "rank_inside": scores.rank_inside(y, preds[kind][here, j], cells)})
    return lines


def truth_lines(df, Y, S, g, name, columns):
    """The best a head can do: the rank inside villages of the true signal s, and its R2 inside cells, per data set."""
    lines = []
    for ds, rows in df.groupby("data_set").indices.items():
        if ds not in data.SCORED:
            continue
        here = np.zeros(len(df), dtype=bool)
        here[rows] = True
        cells = pd.factorize(df.cell.to_numpy()[rows])[0]
        for j, (scenario, r) in enumerate(columns):
            if scenario == "real":
                continue
            y, s = Y[:, j], S[:, j]
            lines.append({"input": name, "scenario": scenario, "repeat": r, "data_set": ds,
                          "rank_inside_truth": scores.rank_inside(y[rows], s[rows], cells),
                          "r2_inside": 1 - inside(y - s, g, here) / inside(y, g, here)})
    return lines


def long_table(df, y, test, preds, setting, fold, name):
    """06's long table of column 0 (the real yields): one row per test field and head."""
    fields = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].reset_index(drop=True)
    return pd.concat([fields.assign(setting=setting, fold=str(fold), arm=name + kind, y=y[test], p=preds[kind][:, 0])
                      for kind in TARGETS], ignore_index=True)


def run_pipeline(df, Y, X, Xc, name, columns):
    """The 06 pipeline (country setting, then village setting) on every column of Y, for one input."""
    lines, real, checks = [], [], []
    for country in HELD:
        train, test = splits.country_split(df, country)
        preds, targets = fit_fold(df, Y, X, Xc, train, test)
        if ("country", country) in CHECK_FOLDS:
            checks += ridge_check(df, X, Xc, targets, test, preds, "country", country, name)
        real.append(long_table(df, Y[:, 0], test, preds, "country", country, name))
        lines += rank_lines(df, Y, test, preds, "country", name, columns)
        print(f"  {name} {country} held out: {len(train):,} train, {len(test):,} test", flush=True)
    for data_set in data.SCORED:
        here = (df.data_set == data_set).to_numpy()
        tests, parts = [], []
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            train, test = train[here[train]], test[here[test]]          # the fields of this data set only
            preds, targets = fit_fold(df, Y, X, Xc, train, test)
            if ("village", (data_set, k)) in CHECK_FOLDS:
                checks += ridge_check(df, X, Xc, targets, test, preds, "village", k, name)
            real.append(long_table(df, Y[:, 0], test, preds, "village", k, name))
            tests.append(test)
            parts.append(preds)
        rows = np.concatenate(tests)
        pooled = {kind: np.vstack([part[kind] for part in parts]) for kind in TARGETS}
        lines += rank_lines(df, Y, rows, pooled, "village", name, columns)
        print(f"  {name} {data_set}: village folds 1-4 done", flush=True)
    return lines, pd.concat(real, ignore_index=True), checks


def rank_table_one(part):
    """scores.rank_table (2,000 village re-draws) for one setting, data set and head, in a worker process."""
    with threadpool_limits(1):
        return scores.rank_table(part, by=("setting", "data_set", "arm"))


def reproduce(real):
    """Column 0 (the real yields) against 06: the largest gap in a prediction, in the rank and in its interval."""
    arms = list(real.arm.unique())
    old = pd.read_parquet(OLD / "predictions.parquet", columns=["field_season_id", "setting", "run", "arm", "p"])
    old = old[(old.run == "new") & old.arm.isin(arms)]
    both = real.merge(old.drop(columns="run"), on=["setting", "field_season_id", "arm"], suffixes=("", "_06"))
    p_gap = both.assign(gap=(both.p - both.p_06).abs()).groupby(["setting", "data_set", "arm"]).agg(
        fields_matched=("gap", "size"), largest_p_gap=("gap", "max")).reset_index()
    parts = sorted((part for _, part in real.groupby(["setting", "data_set", "arm"])), key=len, reverse=True)
    with ProcessPoolExecutor(max_workers=4) as workers:          # the largest first: kenya_oaf
        mine = pd.concat(list(workers.map(rank_table_one, parts)), ignore_index=True)
    ranks06 = pd.read_csv(OLD / "ranks.csv")
    columns = ["setting", "data_set", "arm", "rank_inside", "rank_inside_low", "rank_inside_high"]
    table = mine[columns + ["n_fields"]].merge(ranks06[columns], on=["setting", "data_set", "arm"],
                                               suffixes=("", "_06")).merge(p_gap, on=["setting", "data_set", "arm"])
    table["rank_gap"] = (table.rank_inside - table.rank_inside_06).abs()
    table["interval_gap"] = np.maximum((table.rank_inside_low - table.rank_inside_low_06).abs(),
                                       (table.rank_inside_high - table.rank_inside_high_06).abs())
    return table


def summary(ranks):
    """Per input, scenario, setting and head: the median over the 9 data sets in each repeat, then its
    median, 5 % and 95 % points, lowest and highest over the 20 repeats (the real yields: one value)."""
    per = ranks.groupby(["input", "scenario", "repeat", "setting", "head"], sort=False).rank_inside.agg(
        median_over_data_sets="median", mean_over_data_sets="mean").reset_index()
    out = per.groupby(["input", "scenario", "setting", "head"], sort=False).agg(
        repeats=("repeat", "size"),
        median=("median_over_data_sets", "median"),
        q05=("median_over_data_sets", lambda v: v.quantile(0.05)),
        q95=("median_over_data_sets", lambda v: v.quantile(0.95)),
        lowest=("median_over_data_sets", "min"), highest=("median_over_data_sets", "max"),
        mean_of_means=("mean_over_data_sets", "mean")).reset_index()
    return out


def interaction(ranks):
    """Per input, scenario and repeat: (c - tonnes) abroad - (c - tonnes) at home, and the same for z, three ways:
    the mean over the 9 data sets of the difference per data set (06's +0.06), its median, and from the medians."""
    wide = ranks.pivot_table(index=["input", "scenario", "repeat", "data_set"], columns=["setting", "head"],
                             values="rank_inside")
    lines = []
    for (name, scenario, r), part in wide.groupby(level=[0, 1, 2], sort=False):
        line = {"input": name, "scenario": scenario, "repeat": r}
        for head in ["tonnes", "z", "c"]:
            change = part["country", head] - part["village", head]
            line[f"{head}_abroad_minus_home_mean"] = change.mean()
            line[f"{head}_abroad_minus_home_of_medians"] = part["country", head].median() - part["village", head].median()
        for head in ["c", "z"]:
            each = (part["country", head] - part["country", "tonnes"]) - (part["village", head] - part["village", "tonnes"])
            line[f"{head}_interaction_mean"] = each.mean()
            line[f"{head}_interaction_median"] = each.median()
            line[f"{head}_interaction_of_medians"] = ((part["country", head].median() - part["country", "tonnes"].median())
                                                      - (part["village", head].median() - part["village", "tonnes"].median()))
            line[f"{head}_interaction_data_sets_above_0"] = int((each > 0).sum())
        lines.append(line)
    return pd.DataFrame(lines)


def interaction_summary(inter):
    """Over the 20 repeats of each scenario: the median, 5 % and 95 % points of each number, the share of
    repeats above 0, and the share of repeats at or above the value of the real yields."""
    lines = []
    real = inter[inter.scenario == "real"].set_index("input")
    numbers = [c for c in inter.columns if c not in ("input", "scenario", "repeat")]
    for (name, scenario), part in inter[inter.scenario != "real"].groupby(["input", "scenario"], sort=False):
        for number in numbers:
            v = part[number]
            lines.append({"input": name, "scenario": scenario, "number": number, "real_value": real.loc[name, number],
                          "median": v.median(), "q05": v.quantile(0.05), "q95": v.quantile(0.95),
                          "lowest": v.min(), "highest": v.max(), "share_above_0": float((v > 0).mean()),
                          "share_at_or_above_real": float((v >= real.loc[name, number]).mean())})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    fields = data.load_fields()                       # all open fields: the country setting trains on all of them
    y_real = fields.yield_t_ha.to_numpy()
    g = groups(fields)
    spreads = real_spreads(fields, y_real, g)
    print("real spreads: between / inside cells per data set", {k: round(v, 3) for k, v in spreads[0].items()},
          f"between countries / inside cells {spreads[1]:.3f}")

    ranks, truth, worlds, real, checks = [], [], [], [], []
    with threadpool_limits(4):
        inputs, centred = picture_inputs(fields)
        for index, name in enumerate(PICTURES):
            world = make_world(fields, inputs[name], y_real, g, spreads)
            print(f"{name}: beta from penalty {world['alpha']:g}; on the real yields s has a correlation inside "
                  f"cells of {world['real_corr']:.3f}", flush=True)
            Y, S, columns, facts = all_yields(fields, world, g, index, y_real)
            worlds.append(facts.assign(input=name, beta_penalty=world["alpha"], beta_real_corr=world["real_corr"]))
            truth += truth_lines(fields, Y, S, g, name, columns)
            lines, real_table, found = run_pipeline(fields, Y, inputs[name], centred[name], name, columns)
            ranks += lines
            real.append(real_table)
            checks += found
            del Y, S

    OUT.mkdir(parents=True, exist_ok=True)
    ranks = pd.DataFrame(ranks)
    ranks.to_csv(OUT / "ranks.csv", index=False)
    pd.DataFrame(truth).to_csv(OUT / "truth.csv", index=False)
    pd.concat(worlds, ignore_index=True).to_csv(OUT / "world.csv", index=False)
    checks = pd.DataFrame(checks)
    checks.to_csv(OUT / "ridge_check.csv", index=False)
    check = reproduce(pd.concat(real, ignore_index=True))
    check.to_csv(OUT / "reproduce.csv", index=False)
    table = summary(ranks)
    table.to_csv(OUT / "summary.csv", index=False)
    inter = interaction(ranks)
    inter.to_csv(OUT / "interaction.csv", index=False)
    inter_table = interaction_summary(inter)
    inter_table.to_csv(OUT / "interaction_summary.csv", index=False)

    print(f"check against 06: {len(check)} heads x settings x data sets, largest prediction gap "
          f"{check.largest_p_gap.max():.2e}, largest rank gap {check.rank_gap.max():.2e}, largest interval gap "
          f"{check.interval_gap.max():.2e}, fields matched {int(check.fields_matched.sum()):,} of "
          f"{int(check.n_fields.sum()):,}")
    print(f"many-target Ridge against models.ridge: largest gap {checks.largest_gap.max():.2e} ({len(checks)} fits)")
    if max(check.rank_gap.max(), check.largest_p_gap.max(), check.interval_gap.max()) > 1e-9:
        print("WARNING: column 0 does not give the numbers of 06")
    view = table.pivot_table(index=["input", "scenario"], columns=["setting", "head"], values="median", sort=False)
    print(view.round(3).to_string())
    main = inter_table[inter_table.number == "c_interaction_mean"]
    print(main[["input", "scenario", "real_value", "median", "q05", "q95", "share_above_0",
                "share_at_or_above_real"]].round(3).to_string(index=False))
