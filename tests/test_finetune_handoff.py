"""Downstream readers require the current PF predictions and the exact frozen spatial manifest."""
import json
import runpy
from pathlib import Path

import pandas as pd
import pytest

from cropyield import data
from cropyield.finetune_results import run_directory
from cropyield import finetune_results as provenance


@pytest.fixture
def predict(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/1_rq1_value/14_ladder.py"
    read_pf = runpy.run_path(str(script))["fine_tuned"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CROPYIELD_FINETUNE_SOURCE", raising=False)
    return read_pf


def write_test_receipt(directory, value="test"):
    provenance.write_receipt(directory, {"source": "13_finetune", "fold_protocol": data.FOLD_PROTOCOL,
                                         "fold_sha256": data.FOLD_SHA256, "sha256": value})


def test_only_the_current_spatial_pf_files_are_accepted(predict, monkeypatch):
    archive = Path("results/13_finetune_gpu_run")
    (archive / "parts").mkdir(parents=True)
    outer = pd.DataFrame({"fold": [1, 2, 3, 4], "field_season_id": list("abcd"), "p": [3., 2., 1., 0.]})
    inner = outer.assign(field_season_id=list("badc"), p=outer.p + 10)
    for kind, table in [("outer", outer), ("inner", inner)]:
        table.to_parquet(archive / "parts" / f"survey__PF__{kind}.parquet", index=False)
    with pytest.raises(FileNotFoundError, match="all-year spatial folds"):
        predict("survey")

    current = Path("results/13_finetune")
    current.mkdir()
    write_test_receipt(current)
    for name, source in [("predictions", outer), ("inner_predictions", inner)]:
        table = source.assign(data_set="survey", arm="PF")
        if name == "inner_predictions":
            table = table.assign(run="new")
            table = pd.concat([table, table.assign(run="shuffled", p=-999)])
        all_models = pd.concat([table, table.assign(arm="P0", p=-100), table.assign(data_set="other", p=-10)])
        all_models.to_parquet(current / f"{name}.parquet", index=False)
    assert run_directory("results") == current
    rebuilt = predict("survey")
    for source, new in zip([outer, inner], rebuilt):
        for fold in (1, 2, 3, 4):
            pd.testing.assert_series_equal(source[source.fold == fold].set_index("field_season_id").p, new[fold])
    monkeypatch.setenv("CROPYIELD_FINETUNE_SOURCE", "archive")
    with pytest.raises(ValueError, match="current piece-13 run"):
        run_directory("results")


def test_paper_summaries_do_not_require_row_predictions(predict):
    current = Path("results/13_finetune")
    current.mkdir(parents=True)
    write_test_receipt(current)
    (current / "chosen.csv").write_text("config,fits\ng01,2\n")
    assert run_directory("results", ["chosen.csv"]) == current
    with pytest.raises(FileNotFoundError, match="predictions.parquet"):
        predict("survey")


def test_incomplete_local_run_reports_the_missing_input(predict, monkeypatch):
    current = Path("results/13_finetune")
    current.mkdir(parents=True)
    write_test_receipt(current)
    incomplete = pd.DataFrame({"fold": [1, 2, 3], "field_season_id": list("abc"), "p": [0., 1., 2.],
                               "data_set": "survey", "arm": "PF"})
    incomplete.to_parquet(current / "predictions.parquet")
    with pytest.raises(ValueError, match="Incomplete or duplicate PF predictions for survey"):
        predict("survey")
    with pytest.raises(FileNotFoundError, match="choices.csv"):
        run_directory("results", ["choices.csv"])
    monkeypatch.setenv("CROPYIELD_FINETUNE_SOURCE", "unlisted")
    with pytest.raises(ValueError, match="current piece-13 run"):
        run_directory("results")


def test_each_pf_file_must_match_the_actual_field_ids_of_its_fold():
    script = Path(__file__).resolve().parents[1] / "scripts/1_rq1_value/14_ladder.py"
    align = runpy.run_path(str(script))["align_fine_tuned"]
    pred = pd.Series([1., 3., 2.], index=["one", "two", "three"])
    assert align(pred, ["two", "one", "three"], "survey", 2).tolist() == [3., 1., 2.]
    for keys in [["one", "three"], ["one", "three", "four"]]:
        with pytest.raises(ValueError, match="expected split for survey, fold 2"):
            align(pred, keys, "survey", 2)


def test_training_facts_require_all_and_only_the_paper_surveys_and_folds(tmp_path, monkeypatch):
    from cropyield import data, splits

    script = Path(__file__).resolve().parents[1] / "scripts/1_rq1_value/15_finetune_facts.py"
    current = tmp_path / "results/13_finetune"
    current.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CROPYIELD_FINETUNE_SOURCE", "current")
    pd.DataFrame({"epoch": []}).to_parquet(current / "curves.parquet")
    (current / "predictions.parquet").touch()
    (current / "paired.csv").touch()
    keys = pd.MultiIndex.from_product([data.SCORED, splits.OPEN_FOLDS], names=["data_set", "fold"])
    paper = keys.to_frame(index=False).assign(level="outer")
    for invalid in [paper.iloc[1:], pd.concat([paper, paper.iloc[[0]]]),
                    pd.concat([paper, paper.iloc[[0]].assign(data_set="other")])]:
        invalid.to_csv(current / "choices.csv", index=False)
        with pytest.raises(ValueError, match="must cover exactly the scored surveys and folds"):
            runpy.run_path(str(script), run_name="__main__")


def test_prediction_agreement_reads_pf_from_the_chosen_run():
    script = Path(__file__).resolve().parents[1] / "scripts/1_rq1_value/15_finetune_facts.py"
    inputs = runpy.run_path(str(script))["agreement_inputs"]
    other = pd.DataFrame({"field_season_id": ["x", "y"], "data_set": "survey", "fold": [1, 2],
                          "cell": ["one", "two"], "arm": "M", "p": [.1, .2]})
    previous = pd.concat([other, other.assign(arm="PF", p=-1.)])
    chosen = other.assign(arm="PF", p=[3., 4.]).iloc[::-1]
    received = inputs(previous, chosen)
    assert received[received.arm == "PF"].set_index("field_season_id").p.to_dict() == {"x": 3., "y": 4.}
    with pytest.raises(ValueError, match="different PF field or fold keys"):
        inputs(previous, chosen.assign(fold=3))


def test_paper_requires_the_same_completed_run_for_every_derived_input(tmp_path):
    archive = tmp_path / "13_finetune_gpu_run"
    archive.mkdir()
    (archive / "manifest.json").write_text(json.dumps({"made_from": {"predictions_sha256": "released"}}))
    ladder, facts = tmp_path / "14_ladder", tmp_path / "15_finetune_facts"
    for directory in (ladder, facts):
        directory.mkdir()
        provenance.write_receipt(directory, {"source": archive.name, "sha256": "released"})
    with pytest.raises(ValueError, match="all-year spatial fold receipt"):
        provenance.source_of(archive)

    current = tmp_path / "13_finetune"
    current.mkdir()
    for name in provenance.INPUTS:
        (current / name).write_bytes(name.encode())
    with pytest.raises(ValueError, match="all-year spatial fold receipt"):
        provenance.source_of(current)
    first = provenance.current_source(current)
    provenance.write_receipt(current, {**first, "fold_sha256": "other-partition"})
    with pytest.raises(ValueError, match="different spatial folds"):
        provenance.source_of(current)
    provenance.write_receipt(current, first)
    with pytest.raises(ValueError, match="run_all.py 14 15"):
        provenance.require_same_run(current, ladder, facts)
    provenance.finish_derived(ladder, current, first)
    with pytest.raises(ValueError, match="run_all.py 15'"):
        provenance.require_same_run(current, ladder, facts)

    provenance.write_receipt(current)
    with pytest.raises(ValueError, match="Incomplete fine-tuning run"):
        provenance.require_same_run(current, ladder)
    (current / "inner_predictions.parquet").write_bytes(b"second local fit")
    second = provenance.current_source(current)
    assert first != second
    provenance.write_receipt(current, second)
    with pytest.raises(ValueError, match="run changed"):
        provenance.finish_derived(facts, current, first)
    with pytest.raises(ValueError, match="run_all.py 14"):
        provenance.require_same_run(current, ladder)
    provenance.finish_derived(ladder, current, second)
    (current / "predictions.parquet").unlink()              # paper rendering only needs the run receipt
    provenance.require_same_run(current, ladder)
    provenance.write_receipt(ladder)
    with pytest.raises(ValueError, match="run_all.py 14"):
        provenance.require_same_run(current, ladder)


def test_checkpoints_are_specific_to_data_targets_train_and_evaluation_rows(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import numpy as np
    from cropyield import finetune

    df = pd.DataFrame({"field_season_id": ["a", "b", "c"], "data_set": "survey", "fold": [1, 2, 3],
                       "yield_t_ha": [1., 2., 3.]})
    pictures = pd.DataFrame({"b02_m1": [.1, .2, .3]}, index=df.field_season_id)
    weights = tmp_path / "pretrained.pt"
    weights.write_bytes(b"first set of weights")
    monkeypatch.setattr(finetune, "PRESTO_WEIGHTS", weights)
    directory = finetune.checkpoint_directory(tmp_path, df, pictures, "original")
    assert directory != finetune.checkpoint_directory(tmp_path, df, pictures + .01, "original")
    assert directory != finetune.checkpoint_directory(tmp_path, df.assign(yield_t_ha=12.), pictures, "original")
    assert directory != finetune.checkpoint_directory(tmp_path, df, pictures, "other spatial partition")
    weights.write_bytes(b"second set of weights")
    assert directory != finetune.checkpoint_directory(tmp_path, df, pictures, "original")
    ds = {"df": df, "checkpoint_dir": directory}
    made = []

    def compute():
        made.append(1)
        return np.array([2.5])

    for train, test in [([0, 1], [2]), ([0, 1], [2]), ([1, 2], [0]), ([0, 1], [1])]:
        found = finetune.saved_fit(ds, {}, "g01", 12, 4, np.array(train), np.array(test), "predict", compute)
        np.testing.assert_array_equal(found, [2.5])
    assert len(made) == 3


def test_single_fold_presto_start_uses_only_the_training_rows(monkeypatch):
    pytest.importorskip("torch")
    import numpy as np
    from cropyield import finetune

    train = np.arange(6)
    y = np.array([1., 3., 2., 8., 4., 6., 77.])
    ds = {"df": pd.DataFrame({"fold": [1] * 6 + [3]}), "y": y, "vectors": np.arange(14.).reshape(7, 2)}
    calls = []
    gcv = finetune.penalty_by_gcv

    def observe(x, z):
        calls.append(len(z))
        return gcv(x, z)

    monkeypatch.setattr(finetune, "penalty_by_gcv", observe)
    first = finetune.head_start(ds, train, train, y[train].mean(), y[train].std())
    y[-1] = -999.
    second = finetune.head_start(ds, train, train, y[train].mean(), y[train].std())
    assert calls == [6, 6]
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    ds["df"].loc[0, "fold"] = 0
    with pytest.raises(ValueError, match="only fit development folds"):
        finetune.head_start(ds, train, train, 0., 1.)


def test_wrong_year_scores_reject_stale_fold_keys_before_loading_outcomes(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/2_rq2_where/22_where.py"
    read = runpy.run_path(str(script))["read_wrong_year"]
    monkeypatch.setattr(data, "SCORED", ["survey"])
    fields = pd.DataFrame({"field_season_id": ["a", "b"], "data_set": "survey", "fold": [1, 2]})
    path = tmp_path / "wrong.parquet"
    fitted = pd.concat([fields.assign(model=m, run="new", y=1.) for m in ("M", "G")], ignore_index=True)
    fitted.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(read(path, fields), fitted)
    fitted.loc[0, "fold"] = 0
    fitted.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="development field or spatial fold keys"):
        read(path, fields)


def test_frozen_report_signs_the_four_matching_stacks_without_presto(tmp_path, monkeypatch):
    import hashlib
    import numpy as np

    script = Path(__file__).resolve().parents[1] / "scripts/2_rq2_where/22_where.py"
    publish = runpy.run_path(str(script))["frozen_report"]
    monkeypatch.setitem(publish.__globals__, "load", lambda *args: None)
    monkeypatch.chdir(tmp_path)
    n = 24
    fields = pd.DataFrame({"field_season_id": [f"id{i}" for i in range(n)], "data_set": "s",
                           "fold": np.tile([1, 2, 3, 4], 6), "cell": np.arange(n) // 4, "village": np.arange(n) // 4,
                           "yield_t_ha": np.arange(n, dtype=float)})
    monkeypatch.setattr(data, "load_fields", lambda: fields)
    monkeypatch.setattr(data, "SCORED", ["s"])
    for directory, names in [("11_first_ladder", ["S0", "S0+", "S1+"]), ("12_foundation_models", ["S7+"])]:
        out = Path("results") / directory
        out.mkdir(parents=True)
        key = fields[["field_season_id", "data_set", "fold"]]
        pred = pd.concat([key.assign(run="new", arm=m, p=fields.yield_t_ha + i + 1) for i, m in enumerate(names)])
        pred.to_parquet(out / "predictions.parquet", index=False)
        pd.DataFrame({"arm": names}).to_csv(out / "metrics.csv", index=False)
    publish("ladder")
    root = out / "frozen_only"
    receipt = json.loads((root / "fold_receipt.json").read_text())
    assert receipt["fold_sha256"] == data.FOLD_SHA256
    group = receipt["groups"]["ladder"]
    assert group["rungs"] == ["L0", "L1", "L2", "L3"]
    for piece in ("11_first_ladder", "12_foundation_models"):
        path = Path("results") / piece / "metrics.csv"
        assert group["inputs"][path.as_posix()] == hashlib.sha256(path.read_bytes()).hexdigest()
    for name, digest in group["outputs"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    assert set(pd.read_csv(root / "14_ladder/metrics.csv").arm) == set(group["rungs"])
    pred.iloc[0, pred.columns.get_loc("fold")] = 0
    pred.to_parquet(out / "predictions.parquet", index=False)
    with pytest.raises(ValueError, match="scored development fields"):
        publish("ladder")


def test_frozen_member_fits_are_reused_only_on_identical_rows_features_and_targets(tmp_path, monkeypatch):
    import numpy as np

    script = Path(__file__).resolve().parents[1] / "scripts/1_rq1_value/14_ladder.py"
    module = runpy.run_path(str(script))
    folder, cached = module["frozen_member_directory"], module["cached_members"]
    monkeypatch.setitem(folder.__globals__, "OUT", tmp_path / "14_ladder")
    subjects = pd.DataFrame({"field_season_id": list("abcd"), "data_set": "s", "fold": [1, 2, 3, 4],
                             "yield_t_ha": [1., 2., 3., 4.]})
    values = np.arange(8.).reshape(4, 2)
    inputs = {"M": values}
    root = folder(subjects, inputs)
    assert folder(subjects.assign(yield_t_ha=7.), inputs) != root
    assert folder(subjects, {"M": values * 2}) != root
    assert folder(subjects.iloc[::-1], inputs) != root
    train, test = np.array([0, 2, 3]), np.array([1])
    calls = []

    def fit(*args):
        calls.append(True)
        return {"M": np.array([1.5])}, {"M": np.array([1., np.nan, 2., 3.])}

    monkeypatch.setitem(cached.__globals__, "member_predictions", fit)
    args = (root, 2, subjects, subjects.yield_t_ha.to_numpy(), inputs)
    first = cached(*args, train, test, prepare=True)
    second = cached(*args, train, test, prepare=False)
    for a, b in zip(first, second):
        np.testing.assert_equal(a["M"], b["M"])
    assert len(calls) == 1
    with pytest.raises(ValueError, match="different spatial split"):
        cached(*args, test, train, prepare=False)


def test_frozen_member_agreement_uses_each_available_heads_actual_spatial_fields(tmp_path):
    import numpy as np

    script = Path(__file__).resolve().parents[1] / "scripts/2_rq2_where/22_where.py"
    agreement = runpy.run_path(str(script))["frozen_agreement"]
    fields = pd.DataFrame({"field_season_id": list("abcdefgh"), "data_set": "s",
                           "fold": [1, 2, 3, 4] * 2, "cell": np.repeat([1, 2], 4)})
    reference = fields.drop(columns="cell").assign(arm="M", p=np.arange(8.), run="new")
    test = pd.concat([reference, reference.assign(arm="P", p=3 + 2 * reference.p)], ignore_index=True)
    path = tmp_path / "predictions.parquet"
    test.to_parquet(path, index=False)
    pairs, summary = agreement(fields, path)
    assert pairs.loc[0, ["a", "b", "fields"]].tolist() == ["M", "P", 8]
    assert summary.r_inside.item() == pytest.approx(1.)
    test.loc[len(test)-1, "fold"] = 0
    test.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="spatial field/fold"):
        agreement(fields, path)


def test_two_concurrent_frozen_group_publications_keep_both_signatures(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/2_rq2_where/22_where.py"
    publish = runpy.run_path(str(script))["publish_frozen_index"]
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    context = {"fold_sha256": data.FOLD_SHA256}
    result = {**context, "rungs": ["L0", "L1", "L2", "L3"], "inputs": {}, "outputs": {}}
    (receipts / "ladder.json").write_text(json.dumps(result))
    replace = Path.replace

    def simultaneous(src, dest):
        if dest.name == "fold_receipt.json" and not (receipts / "where.json").exists():
            (receipts / "where.json").write_text(json.dumps(result))
        return replace(src, dest)

    monkeypatch.setattr(Path, "replace", simultaneous)
    publish(tmp_path, context)
    assert set(json.loads((tmp_path / "fold_receipt.json").read_text())["groups"]) == {"where", "ladder"}
