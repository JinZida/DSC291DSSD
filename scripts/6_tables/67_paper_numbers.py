"""Write the empirical quantities cited in the manuscript from the public result tables.

Run after pieces 05–66. The PDF can be rebuilt using these aggregates alone.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield.finetune_results import require_same_run, run_directory
from cropyield.verify_run import TRANSFER_RUNS


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "report/generated/paper_numbers.tex"


def number(value, digits=3, signed=False):
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite manuscript value: {value}")
    value = round(value, digits) or 0.
    shown = f"{value:{'+' if signed and value else ''}.{digits}f}"
    return rf"\ensuremath{{{shown}}}"


def interval(row, column="value", digits=3, scale=1, signed=True):
    """A reported point and its paired bounds retain the source direction and units."""
    point = number(scale * row[column], digits, signed)
    low, high = (number(scale * row[k], digits) for k in ("low", "high"))
    return f"{point} ({low} to {high})"


def keyed(path, *columns):
    """One public result per lookup key. A duplicate makes the empirical claim ambiguous."""
    table = pd.read_csv(path).set_index(list(columns))
    if not table.index.is_unique:
        raise ValueError(f"Duplicate {columns} in {path}")
    return table.sort_index()


def cohort_numbers(results):
    counts = pd.read_csv(results / "05_data/dataset_counts.csv")
    folds = pd.read_csv(results / "35_cluster_check/fold_counts.csv")
    audit = pd.read_csv(results / "35_cluster_check/coverage.csv")
    scored_folds = folds[folds.data_set.isin(counts.loc[counts.role == "scored", "data_set"])]
    kenya = scored_folds[scored_folds.data_set == "kenya_oaf"].set_index("fold")
    scored = counts[counts.role == "scored"].open.sum()
    if (folds.duplicated(["data_set", "fold"]).any() or set(folds.fold) != set(range(5))
            or set(folds.data_set) != set(counts.data_set) or len(folds) != 5 * len(counts)
            or folds.loc[folds.retained > 0, "minimum_separation_km"].min() < 2
            or len(audit) != len(TRANSFER_RUNS) or set(zip(audit.stage, audit.setting, audit.run)) != TRANSFER_RUNS
            or (audit[["sealed_fields", "duplicate_rows", "missing_rows", "unexpected_rows"]] != 0).any().any()
            or (audit.expected_fields != scored).any() or (audit.observed_fields != scored).any()):
        raise ValueError("The spatial-fold coverage audit is incomplete or disagrees with the saved predictions")
    sealed = folds[folds.fold == 0].retained.sum()
    kept, opened = counts.kept.sum(), counts.open.sum()
    if (folds.retained.sum() != kept or sealed != counts.locked.sum() or kept != opened + sealed
            or folds.development.sum() != opened or folds.sealed.sum() != sealed):
        raise ValueError("The cohort counts differ between pieces 05 and 35")
    history = pd.read_csv(results / "06_folds/holdout_history.csv").sum(numeric_only=True)
    if (history.sealed != sealed or history.prior_scored + history.prior_training_only != history.prior_development
            or history.prior_development + history.historically_locked != sealed
            or history.legacy_linked + history.no_identified_prior_use != history.historically_locked
            or history.earlier_prediction_confirmed + history.legacy_cohort_evidence_only != history.legacy_linked):
        raise ValueError("Historical membership counts do not reconcile with the current seal")
    return {"kept": f"{kept:,}", "sealed": f"{sealed:,}", "open": f"{opened:,}", "scored": f"{scored:,}",
            "trainOnly": f"{opened-scored:,}", "separation": number(folds.minimum_separation_km.min(), 5),
            "rankFields": f"{scored_folds.rank_fields.sum():,}", "eligibleVisits": f"{scored_folds.visit_fields.sum():,}",
            "kenyaFold": f"{kenya.loc[2, 'development']:,}",
            "kenyaShare": number(100 * kenya.loc[2, "development"] / kenya.development.sum(), 1),
            "priorDevelopment": f"{history.prior_development:,}", "priorScored": f"{history.prior_scored:,}",
            "priorTrainOnly": f"{history.prior_training_only:,}", "legacyLinked": f"{history.legacy_linked:,}",
            "legacyPred": f"{history.earlier_prediction_confirmed:,}", "legacyCohort": f"{history.legacy_cohort_evidence_only:,}",
            "unidentified": f"{history.no_identified_prior_use:,}"}


def ladder_numbers(results):
    ladder = results / "14_ladder"
    metrics = pd.read_csv(ladder / "metrics.csv")
    median = metrics.groupby("arm").r2.median()
    steps = keyed(ladder / "pooled.csv", "a", "b")
    side = keyed(ladder / "side_pooled.csv", "a", "b")
    pf = keyed(results / "15_finetune_facts/promised.csv", "data_set").loc["pooled"]
    values = {name: number(median[arm], 2) for name, arm in
              [("placeR", "L0"), ("yearR", "L1"), ("spectralR", "L2"), ("topR", "L4")]}
    for name, a, b in [("totalRMSE", "L4", "L1"), ("spectralRMSE", "L2", "L1"),
                       ("frozenRMSE", "L3", "L2"), ("pfRMSE", "L4", "L3")]:
        values[name] = interval(steps.loc[(a, b)], "percent", 2 if name == "pfRMSE" else 1)
    values["seasonalRMSE"] = interval(side.loc[("L3s", "L2")], "percent", 1)
    values["annualRMSE"] = interval(side.loc[("L3a", "L2")], "percent", 1)
    values["pfValidation"] = number(pf.validation, 1, True)
    values["pfTest"] = interval(pf.rename({"test_low": "low", "test_high": "high"}), "test", 1)
    return values


def where_numbers(results, top_arm="L4"):
    folder = results / "22_where"
    rows = keyed(folder / "pooled.csv", "scope", "arm", "score")
    all_fields = rows.loc["all fields"]
    top = all_fields.loc[top_arm]
    large = rows.loc[("village-seasons of 3 or more", top_arm)]
    wrong = keyed(folder / "wrong_year_pooled.csv", "model", "what")
    increment = keyed(folder / "pooled_steps.csv", "scope", "a", "b", "score").loc[("all fields", "L3", "L2")]
    ceiling = pd.read_csv(folder / "ceiling.csv").query("label == 'mean of both measures' and arm == @top_arm").set_index("scope")
    twins = keyed(folder / "same_pictures.csv", "data_set")
    values = {"meanR": number(top.loc["r2", "value"], 2), "varBetween": number(100 * top.loc["s", "value"], 0),
              "betweenShare": number(100 * top.loc["part_between", "value"] / top.loc["r2", "value"], 0),
              "largeBetween": number(large.loc["part_between", "value"], 2),
              "largeInside": number(large.loc["part_inside", "value"], 2),
              "boxReliability": number(ceiling.loc["inside", "reliability"], 2),
              "boxSkill": number(ceiling.loc["inside", "r2"], 2),
              "kenyaTwins": number(100 * twins.loc["kenya_oaf", "share"], 1),
              "tanzaniaTwins": number(100 * twins.loc["tanzania_oaf", "share"], 1)}
    for key, source in [("betweenPart", "part_between"), ("insidePart", "part_inside"), ("topRank", "rank_inside")]:
        values[key] = number(top.loc[source, "value"], 2)
    for arm, key in [("L1", "placeYearRank"), ("L2", "spectralRank"), ("L3", "frozenRank")]:
        values[key] = number(all_fields.loc[(arm, "rank_inside"), "value"], 3)
    values["frozenInsideGain"] = interval(increment.loc["part_inside"], digits=3)
    values["frozenBetweenGain"] = interval(increment.loc["part_between"], digits=3)
    for arm, label in [("M", "Ridge"), ("G", "Tree")]:
        for target, suffix in [("true", "Now"), ("wrong", "Previous")]:
            values[label + suffix] = number(wrong.loc[(arm, target), "value"], 2)
        values[label + "YearGain"] = interval(wrong.loc[(arm, "true - wrong")], digits=2)
    return values


def transfer_numbers(results):
    score = keyed(results / "32_transfer_split/pooled.csv", "setting", "input", "model", "score")
    v = {}
    for setting, prefix in [("village", "home"), ("country", "abroad")]:
        for arm, label in [("tonnes", "T"), ("z", "Z"), ("c", "C")]:
            v[prefix + label] = number(score.loc[(setting, "S", arm, "rank_inside"), "mean"])
        v[prefix + "Between"] = number(score.loc[(setting, "S", "tonnes", "rank_between"), "mean"])
        v[prefix + "Gain"] = interval(score.loc[(setting, "S", "c - tonnes", "rank_inside")], "mean")
    v["changeBetween"] = interval(score.loc[("abroad - home", "S", "tonnes", "rank_between")], "mean")
    v["changeInside"] = interval(score.loc[("abroad - home", "S", "tonnes", "rank_inside")], "mean")
    v["changeCentred"] = interval(score.loc[("abroad - home", "S", "c", "rank_inside")], "mean")
    v["interaction"] = interval(score.loc[("abroad - home", "S", "c - tonnes", "rank_inside")], "mean")
    v["beyondZ"] = interval(score.loc[("country", "S", "c - z", "rank_inside")], "mean")
    pairs = pd.read_csv(results / "31_targets/families.csv").query("setting == 'country' and a == 'Sc' and b == 'S'")
    if len(pairs) != 9 or not pairs.data_set.is_unique:
        raise ValueError("Expected one transfer contrast per scored survey")
    v["surveyPositive"] = str((pairs.difference > 0).sum())
    v["surveyClear"] = str(((pairs.difference > 0) & (pairs.p_holm < .05)).sum())
    individual = score.xs(("country", "c - tonnes", "rank_inside"), level=["setting", "model", "score"]).drop("S")
    v["headPositive"] = str((individual["mean"] > 0).sum())
    v["headClear"] = str((individual.low > 0).sum())
    ranks = score.xs(("country", "rank_inside"), level=["setting", "score"])["mean"].unstack("model").drop("S")
    v["headHighest"] = str((ranks.c > ranks[["tonnes", "z"]].max(axis=1)).sum())
    rank = pd.read_csv(results / "31_targets/ranks.csv").query("setting == 'country' and arm == 'S'")
    v["negativeTonnes"] = str((rank.r2 < 0).sum())
    within = pd.read_csv(results / "32_transfer_split/local_order.csv").set_index("data_set").loc["pooled"]
    v.update(orderCells=f"{int(within.eligible_cells):,}", orderT=number(within.tonnes), orderC=number(within.centred),
             orderGain=interval(within, "difference"))
    one = pd.read_csv(results / "33_why_centring/paired.csv").query("setting == 'country' and data_set == 'pooled'")
    v["oneSideGap"] = number(one[one.a.isin(["Xc", "Yc"]) & (one.b == "C")].value.abs().max())
    geo = pd.read_csv(results / "33_why_centring/place_classifier.csv")
    for name, group in [("rawCountry", "as it is"), ("centredCountry", "centred in its village")]:
        rates = 100 * geo[geo.inputs == group].balanced_accuracy
        v[name] = f"{number(rates.min(), 0)}--{number(rates.max(), 0)}"
    return v


def tuning_numbers(results):
    path = results / "34_tuning_checks"
    protocols = keyed(path / "protocols.csv", "data_set", "metric", "arm", "protocol")
    tuned = protocols.loc[("pooled", "rank_inside", "C-T")]
    if set(tuned.index) != {"spatial", "original"}:
        raise ValueError("Expected the two target-construction checks on the same spatial folds")
    grid = pd.read_csv(path / "fixed_lambda.csv").query("data_set == 'pooled' and arm == 'C-T'")
    if set(grid.weight_rule) != {"spatial"}:
        raise ValueError("Fixed-penalty results contain another set of weight folds")
    for metric in ["rank_inside", "recall"]:
        penalties = np.sort(grid[grid.metric == metric].alpha.to_numpy())
        if len(penalties) != 17 or not np.allclose(penalties, np.logspace(-3, 5, 17), rtol=1e-9, atol=0):
            raise ValueError(f"Missing or duplicated fixed penalties for {metric}")
    rank, recall = (grid[grid.metric == metric] for metric in ["rank_inside", "recall"])
    return {"innerFormed": number(tuned.loc["spatial", "value"], 5), "outerFormed": number(tuned.loc["original", "value"], 5),
            "gridLow": number(rank.value.min()), "gridHigh": number(rank.value.max()), "gridClear": str((rank.low > 0).sum()),
            "gridRecallZero": str(((recall.low <= 0) & (recall.high >= 0)).sum())}


def country_weight_numbers(results):
    path = results / "34_tuning_checks"
    keys = ("protocol", "data_set", "metric", "arm")
    table = keyed(path / "country_weights.csv", *keys)
    columns = ["value", "low", "high"]
    main = keyed(path / "protocols.csv", *keys).loc["spatial", columns]
    repeat = table.loc["spatial", columns]
    if not repeat.index.equals(main.index) or not np.allclose(repeat, main, rtol=0, atol=1e-9, equal_nan=True):
        raise ValueError("The matched spatial comparator differs from the primary tuning analysis")
    rank = table.loc[("country_weights", "pooled", "rank_inside")]
    gain = rank.loc["C-T"]
    change = {"value": gain.change_from_primary, "low": gain.change_low, "high": gain.change_high}
    return {"countryWeightGain": interval(gain), "countryWeightChange": interval(change),
            "countryWeightTonnesMove": number(rank.loc["T", "change_from_primary"], signed=True),
            "countryWeightCentredMove": number(rank.loc["C", "change_from_primary"], 4, signed=True),
            "countryWeightRecallGain": interval(table.loc[("country_weights", "pooled", "recall", "C-T")],
                                               digits=1, scale=100)}


def visit_numbers(results):
    path = results / "41_visit_lists"
    rec = keyed(path / "recall.csv", "data_set", "list")
    pairs = keyed(path / "paired.csv", "a", "data_set", "b").loc["Sc abroad"]
    slots = keyed(path / "all_visits.csv", "list")
    c = slots.loc["Sc abroad"]
    values = {"visitFields": f"{int(c.fields):,}", "visitLists": f"{int(c.lists):,}", "visitSlots": f"{int(c.visits):,}",
              "slotC": number(100 * c.recall, 1), "slotChance": number(100 * slots.loc["chance", "recall"], 1),
              "kenyaLists": f"{int(rec.loc[('kenya_oaf', 'Sc abroad'), 'lists']):,}"}
    for key, arm in [("recC", "Sc abroad"), ("recT", "S abroad"), ("recChance", "chance"), ("recHome", "Sc home")]:
        values[key] = number(100 * rec.loc[("pooled", arm), "recall"], 1)
    for key, arm in [("visitChanceGain", "chance"), ("visitTargetGain", "S abroad"), ("visitHomeGain", "Sc home")]:
        values[key] = interval(pairs.loc[("pooled", arm)], "difference", 1, scale=100)
    by = pairs.xs("chance", level="b").drop("pooled")
    values["visitClear"] = str(((by.difference > 0) & (by.p_holm < .05)).sum())
    return values


def main():
    require_same_run(run_directory(RESULTS), RESULTS / "14_ladder", RESULTS / "15_finetune_facts", RESULTS / "22_where")
    values = {k: v for compute in [cohort_numbers, ladder_numbers, where_numbers, transfer_numbers, tuning_numbers, country_weight_numbers,
                                   visit_numbers] for k, v in compute(RESULTS).items()}
    if values["eligibleVisits"] != values["visitFields"]:
        raise ValueError("The visit-list field count differs from the fold coverage audit")
    write_numbers(values, OUT)


def write_numbers(values, destination):
    lines = ["% Empirical quantities from pieces 05–41, built by 67_paper_numbers.py."]
    lines += [rf"\expandafter\def\csname result@{key}\endcsname{{{value}}}" for key, value in sorted(values.items())]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(values)} manuscript quantities to {destination}")


if __name__ == "__main__":
    main()
