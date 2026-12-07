"""15  Facts of the fine-tuning run of piece 13, for the paper (RQ1). No model is fitted.

    recipe.json     the network and one training run, read from src/cropyield/finetune.py: layers, sizes, optimizer,
                    the 12 settings, epochs, seeds                                              (needs torch)
    network.csv     each part of the network: how many numbers it holds, how many of them are trained, and
                    is the part used with our input                                             (needs torch)
    steps.csv       each final fit (data set x test fold): fields, batches per epoch, the chosen setting and
                    epochs, gradient steps = batches per epoch x epochs                         (needs torch)
    promised.csv    fine-tuned against frozen, RMSE change in %: what the inner folds promised at the chosen
                    setting and epochs, and what the test folds delivered
    agreement.csv   how alike are the members of the ladder: the correlation of the test predictions of two
                    members, over all fields and inside villages                                (piece 14)

Reads the selected piece-13 run (PIECE below) and results/14_ladder/predictions.parquet.
The paper uses results/13_finetune/ from the all-year spatial folds. The receipt identifies the fold manifest.
The recipe and network counts describe finetune.py. Step counts combine the GPU choices with the
observed batch counts. Promised gains come from the validation curves and held-out scores.
Writes results/15_finetune_facts/, including agreement_summary.csv for the pairs of members.
Run from the repository folder with the Python that has torch:
    $env:PYTHONPATH = "src"
    C:/Users/flori/.venvs/fm-gpu/Scripts/python.exe scripts/1_rq1_value/15_finetune_facts.py          (about 3 minutes)
A Python with no torch writes promised.csv, agreement.csv and agreement_summary.csv.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield import data, scores, splits
from cropyield.finetune_results import finish_derived, run_directory, source_of, write_receipt

OUT = Path("results/15_finetune_facts")
RESULTS = Path("results")      # the saved run of piece 13
LADDER = Path("results/14_ladder")
FROZEN = ["P", "GL", "GB", "OE", "AE", "TS", "MK"]              # the seven frozen foundation models
SPECTRAL = ["A1", "M", "G"]
PARTS = {"eo_patch_embed": "linear projections of the band groups", "latlon_embed": "position token",
         "channel_embed": "band-group code (learned)", "month_embed": "month code (fixed table)",
         "pos_embed": "place-in-series code (fixed table)", "blocks": "transformer blocks", "norm": "last LayerNorm",
         "dw_embed": "land-cover tokens"}


def size(parameters):
    return int(sum(p.numel() for p in parameters))


def trained(parameters):
    return int(sum(p.numel() for p in parameters if p.requires_grad))


# ---------------------------------------------------------------- the network and the recipe (needs torch)

def network(finetune):
    """One line per part of the network. `with_our_input` = the numbers of the part that our input reaches
    (radar, weather, terrain and land cover are not given, so their projections are never used)."""
    model = finetune.PrestoYield(0.1)
    e = model.encoder
    reached = {"eo_patch_embed": size(p for group in finetune.GROUPS for p in e.eo_patch_embed[group].parameters()),
               "dw_embed": 0}
    lines = []
    for name, child in e.named_children():
        lines.append({"part": name, "what": PARTS.get(name, ""), "numbers": size(child.parameters()),
                      "trained": trained(child.parameters())})
    for name, p in e.named_parameters(recurse=False):
        lines.append({"part": name, "what": PARTS.get(name, ""), "numbers": int(p.numel()),
                      "trained": int(p.numel()) if p.requires_grad else 0})
    lines.append({"part": "head", "what": "Dropout, Linear 128 -> 1", "numbers": size(model.head.parameters()),
                  "trained": trained(model.head.parameters())})
    table = pd.DataFrame(lines)
    table["with_our_input"] = [reached.get(part, numbers) for part, numbers in zip(table.part, table.numbers)]
    assert table.numbers[table.part != "head"].sum() == size(e.parameters())
    return table, model


def recipe(finetune, model, table):
    """The network and one training run as the code has them."""
    e = model.encoder
    encoder = table[table.part != "head"]
    return {"encoder": "Presto (nasaharvest/presto), pre-trained weights",
            "width": int(e.norm.normalized_shape[0]), "blocks": len(e.blocks),
            "heads": int(e.blocks[0].attn.num_heads), "mlp_width": int(e.blocks[0].mlp.fc1.out_features),
            "band_groups": {group: len(channels) for group, channels in finetune.GROUPS.items()},
            "code_widths": {"month": int(e.month_embed.weight.shape[1]), "band_group": int(e.channel_embed.weight.shape[1]),
                            "place_in_series": int(e.pos_embed.shape[-1])},
            "encoder_numbers": int(encoder.numbers.sum()), "encoder_trained": int(encoder.trained.sum()),
            "head_numbers": int(table.numbers[table.part == "head"].iloc[0]),
            "loss": "mean squared error of the z-score of the yield", "epochs": finetune.EPOCHS,
            "head_lr_factor": finetune.HEAD_LR_FACTOR, "grad_clip": finetune.GRAD_CLIP, "seeds": list(finetune.SEEDS),
            "batch_size": {"default": finetune.batch_size(1), "more_than_5000_fields": finetune.batch_size(5001)},
            "base": finetune.BASE, "grid": finetune.GRID}


def steps(finetune, choices):
    """Each final fit of the saved run: how many gradient steps did it take? The batches are cut as in
    finetune.train_network (fields with the same number of months, at most one batch size)."""
    fields, pictures = data.load_fields(), data.load_pictures()
    outer = choices[choices.level == "outer"].set_index(["data_set", "fold"])
    lines = []
    for data_set in data.SCORED:
        df = fields[fields.data_set == data_set].reset_index(drop=True)
        count = finetune.network_inputs(pictures, df.field_season_id)["count"]
        batch = finetune.batch_size(len(df))
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            usable = train[count[train] > 0]
            chose = outer.loc[(data_set, k)]
            assert len(train) == chose.n_fit, (data_set, k)          # the rows of the saved run
            per_epoch = len(finetune.batches(usable, count, batch))
            lines.append({"data_set": data_set, "fold": k, "fields": len(df), "train": len(train), "test": len(test),
                          "batch": batch, "steps_per_epoch": per_epoch, "config": chose.config,
                          "epochs": int(chose.epochs), "steps": per_epoch * int(chose.epochs),
                          "months_median": float(np.median(count)), "months_least": int(count[count > 0].min()),
                          "tokens_median": int(1 + len(finetune.GROUPS) * np.median(count)),
                          "fields_with_no_month": int((count == 0).sum())})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- promised and delivered

def zero_step(curves):
    """The validation error before any step, for each final fit: epoch 0 is the frozen network with its Ridge
    head, the same for every setting. The mean over the inner folds of the fit."""
    start = curves[(curves.level == "outer") & (curves.epoch == 0)]
    return start.groupby(["data_set", "fold"]).val_mse.mean()


def promised(curves, choices, paired):
    """RMSE change of the fine-tuned against the frozen network, in %, per data set.
    validation = what the inner folds showed at the chosen setting and epochs (mean of the final fits, with the
    least and the most); test = what the test folds showed (PF against P0, with the 95 % interval)."""
    outer = choices[choices.level == "outer"].set_index(["data_set", "fold"])
    change = 100 * (np.sqrt(outer.val_mse / zero_step(curves).reindex(outer.index)) - 1)
    by = change.groupby("data_set")
    test = paired[(paired.a == "PF") & (paired.b == "P0")].set_index("data_set")
    table = pd.DataFrame({"fits": by.size(), "validation": by.mean(), "validation_min": by.min(),
                          "validation_max": by.max()})
    table["test"] = test.rmse_change_percent.reindex(table.index)
    table["test_low"] = test.rmse_change_percent_low.reindex(table.index)
    table["test_high"] = test.rmse_change_percent_high.reindex(table.index)
    table["test_p_holm"] = test.rmse_p_holm.reindex(table.index)
    return table.reset_index()


def with_the_mean(table, pooled):
    """One more line: the mean of the data sets. Its test interval is the pooled effect of piece 13's predictions."""
    mean = {"data_set": "pooled", "fits": int(table.fits.sum()), "validation": table.validation.mean(),
            "validation_min": table.validation.min(), "validation_max": table.validation.max(),
            "test": pooled["percent"], "test_low": pooled["low"], "test_high": pooled["high"],
            "test_p_holm": pooled["p"]}
    return pd.concat([table, pd.DataFrame([mean])], ignore_index=True)


# ---------------------------------------------------------------- how alike are the members?

def agreement(pred, members):
    """The correlation of the test predictions of two members, per data set: over all fields (r) and after the
    mean of the village-season is taken from both (r_inside)."""
    lines = []
    for data_set, part in pred[pred.arm.isin(members)].groupby("data_set"):
        wide = part.pivot(index="field_season_id", columns="arm", values="p")
        cells = part.drop_duplicates("field_season_id").set_index("field_season_id").cell.reindex(wide.index).to_numpy()
        for a, b in itertools.combinations([m for m in members if m in wide], 2):
            ok = wide[[a, b]].notna().all(axis=1).to_numpy()
            pa, pb = wide[a].to_numpy()[ok], wide[b].to_numpy()[ok]
            lines.append({"data_set": data_set, "a": a, "b": b, "fields": int(ok.sum()),
                          "r": float(np.corrcoef(pa, pb)[0, 1]),
                          "r_inside": float(np.corrcoef(scores.centred(pa, cells[ok]),
                                                        scores.centred(pb, cells[ok]))[0, 1])})
    return pd.DataFrame(lines)


def agreement_summary(table):
    """The mean over the data sets and the pairs, for three kinds of pair."""
    kind = np.where(table.a.isin(FROZEN) & table.b.isin(FROZEN), "two frozen models",
                    np.where(table.a.isin(SPECTRAL) & table.b.isin(SPECTRAL), "two spectral members",
                             "a spectral member and a frozen model"))
    by = table.assign(kind=kind).groupby("kind")
    return by.agg(pairs=("r", "size"), r=("r", "mean"), r_least=("r", "min"), r_inside=("r_inside", "mean"),
                  r_inside_least=("r_inside", "min")).reset_index()


def agreement_inputs(ladder, network):
    """Use PF from the selected fine-tuning run, aligned to the other members' fields and folds."""
    keys = ["data_set", "fold", "field_season_id", "cell"]
    columns = [*keys, "arm", "p"]
    other = ladder.loc[ladder.arm.isin(SPECTRAL + FROZEN), columns]
    pf = network.loc[network.arm == "PF", columns]
    expected = pd.MultiIndex.from_frame(other.loc[other.arm == "M", keys])
    actual = pd.MultiIndex.from_frame(pf[keys])
    if not actual.is_unique or not expected.is_unique or not expected.symmetric_difference(actual).empty:
        raise ValueError("The fine-tuning run and the ladder have different PF field or fold keys")
    return pd.concat([other, pf], ignore_index=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    PIECE = run_directory(RESULTS, ("curves.parquet", "choices.csv", "paired.csv", "predictions.parquet"))
    print("fine-tuning facts from", PIECE, flush=True)
    curves = pd.read_parquet(PIECE / "curves.parquet")
    choices = pd.read_csv(PIECE / "choices.csv")
    outer = choices.loc[choices.level == "outer", ["data_set", "fold"]]
    expected = pd.MultiIndex.from_product([data.SCORED, splits.OPEN_FOLDS], names=outer.columns)
    if outer.duplicated().any() or not expected.symmetric_difference(pd.MultiIndex.from_frame(outer)).empty:
        raise ValueError(f"Outer fine-tuning choices must cover exactly the scored surveys and folds in {PIECE / 'choices.csv'}")
    source = source_of(PIECE)

    start = curves[(curves.level == "outer") & (curves.epoch == 0)]
    spread = start.groupby(["data_set", "fold", "inner_fold"]).val_mse.agg(lambda v: v.max() / v.min() - 1).max()
    print(f"epoch 0 is the same for every setting: largest relative gap {spread:.1e}")
    assert spread < 1e-4

    table = promised(curves, choices, pd.read_csv(PIECE / "paired.csv"))
    network_predictions = pd.read_parquet(PIECE / "predictions.parquet")
    pooled = scores.pooled_effect(network_predictions, "PF", "P0")
    table = with_the_mean(table, pooled)
    write_receipt(OUT)
    table.to_csv(OUT / "promised.csv", index=False)
    print(table.round(2).to_string(index=False))

    members = SPECTRAL + FROZEN + ["PF"]
    other = pd.read_parquet(LADDER / "predictions.parquet", columns=["data_set", "fold", "field_season_id", "cell", "arm", "p"])
    alike = agreement(agreement_inputs(other, network_predictions), members)
    alike.to_csv(OUT / "agreement.csv", index=False)
    agreement_summary(alike[~alike.a.eq("PF") & ~alike.b.eq("PF")]).to_csv(OUT / "agreement_summary.csv", index=False)
    print(pd.read_csv(OUT / "agreement_summary.csv").round(3).to_string(index=False))

    try:
        from cropyield import finetune
    except ImportError:
        print("no torch: recipe.json, network.csv and steps.csv are not written; run piece 15 with torch for the full paper")
    else:
        parts, model = network(finetune)
        parts.to_csv(OUT / "network.csv", index=False)
        (OUT / "recipe.json").write_text(json.dumps(recipe(finetune, model, parts), indent=2))
        print(parts.to_string(index=False))
        taken = steps(finetune, choices)
        taken.to_csv(OUT / "steps.csv", index=False)
        finish_derived(OUT, PIECE, source)
        print(taken.groupby("data_set").agg(train=("train", "median"), batch=("batch", "first"),
                                            steps_per_epoch=("steps_per_epoch", "median"), epochs=("epochs", "median"),
                                            steps_least=("steps", "min"), steps_most=("steps", "max")).to_string())
    print("tables in", OUT)
