"""Downstream readers accept the archived PF parts and the outputs written by current piece 13."""
import json
import runpy
from pathlib import Path

import pandas as pd
import pytest

from cropyield.finetune_results import run_directory
from cropyield import finetune_results as provenance


@pytest.fixture
def predict(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/1_rq1_value/14_ladder.py"
    read_pf = runpy.run_path(str(script))["fine_tuned"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CROPYIELD_FINETUNE_SOURCE", raising=False)
    return read_pf


def test_archived_and_combined_pf_files_are_interchangeable(predict, monkeypatch):
    archive = Path("results/13_finetune_gpu_run")
    (archive / "parts").mkdir(parents=True)
    outer = pd.DataFrame({"fold": [1, 2, 3, 4], "field_season_id": list("abcd"), "p": [3., 2., 1., 0.]})
    inner = outer.assign(field_season_id=list("badc"), p=outer.p + 10)
    for kind, table in [("outer", outer), ("inner", inner)]:
        table.to_parquet(archive / "parts" / f"survey__PF__{kind}.parquet", index=False)
    saved = predict("survey")

    current = Path("results/13_finetune")
    current.mkdir()
    for name, source in [("predictions", outer), ("inner_predictions", inner)]:
        table = source.assign(data_set="survey", arm="PF")
        if name == "inner_predictions":
            table = table.assign(run="new")
            table = pd.concat([table, table.assign(run="shuffled", p=-999)])
        all_models = pd.concat([table, table.assign(arm="P0", p=-100), table.assign(data_set="other", p=-10)])
        all_models.to_parquet(current / f"{name}.parquet", index=False)
    assert run_directory("results") == current
    rebuilt = predict("survey")
    for old, new in zip(saved, rebuilt):
        for fold in (1, 2, 3, 4):
            pd.testing.assert_series_equal(old[fold], new[fold])
    monkeypatch.setenv("CROPYIELD_FINETUNE_SOURCE", "archive")
    assert run_directory("results") == archive


def test_paper_summaries_do_not_require_row_predictions(predict):
    archive = Path("results/13_finetune_gpu_run")
    archive.mkdir(parents=True)
    (archive / "chosen.csv").write_text("config,fits\ng01,2\n")
    assert run_directory("results", ["chosen.csv"]) == archive
    with pytest.raises(FileNotFoundError, match="survey__PF__outer"):
        predict("survey")


def test_incomplete_local_run_reports_the_missing_input(predict, monkeypatch):
    current = Path("results/13_finetune")
    current.mkdir(parents=True)
    incomplete = pd.DataFrame({"fold": [1, 2, 3], "field_season_id": list("abc"), "p": [0., 1., 2.],
                               "data_set": "survey", "arm": "PF"})
    incomplete.to_parquet(current / "predictions.parquet")
    with pytest.raises(ValueError, match="Incomplete or duplicate PF predictions for survey"):
        predict("survey")
    with pytest.raises(FileNotFoundError, match="choices.csv"):
        run_directory("results", ["choices.csv"])
    monkeypatch.setenv("CROPYIELD_FINETUNE_SOURCE", "unlisted")
    with pytest.raises(ValueError, match="must be 'current' or 'archive'"):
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
        provenance.finish_derived(directory, archive, provenance.source_of(archive))
    provenance.require_same_run(archive, ladder, facts)       # a checkout with only paper summaries

    current = tmp_path / "13_finetune"
    current.mkdir()
    for name in provenance.INPUTS:
        (current / name).write_bytes(name.encode())
    first = provenance.source_of(current)                   # a complete local run predating receipts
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
