"""The separately published edition uses only signed, four-rung spatial estimates."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("before_presto", ROOT / "report/build_before_presto.py")
edition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edition)


def test_frozen_edition_requires_matching_source_files_and_rungs(tmp_path):
    results = tmp_path / "results"
    folder = results / "frozen"
    receipt = {"fold_protocol": edition.data.FOLD_PROTOCOL, "fold_sha256": edition.data.FOLD_SHA256, "groups": {}}
    for group, names in [("ladder", ("14_ladder/metrics", "14_ladder/steps", "14_ladder/pooled")),
                         ("where", ("22_where/pooled", "22_where/pooled_steps", "22_where/between_minus_inside", "22_where/ceiling",
                                    "22_where/same_pictures")),
                         ("wrong_year", ("22_where/wrong_year_pooled",))]:
        record = receipt["groups"][group] = {"rungs": edition.RUNGS.copy(), "outputs": {}, "inputs": {}}
        for name in names:
            path = folder / f"{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name, encoding="utf-8")
            record["outputs"][f"{name}.csv"] = edition.digest(path)
    for name in ("wrong_year", "pairs"):
        path = results / "21_why" / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
        receipt["groups"]["wrong_year"]["inputs"][f"results/21_why/{name}.csv"] = edition.digest(path)
    for name in ("11_first_ladder", "12_foundation_models"):
        path = results / name / "metrics.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
        receipt["groups"]["ladder"]["inputs"][f"results/{name}/metrics.csv"] = edition.digest(path)
    target = folder / "fold_receipt.json"
    target.write_text(json.dumps(receipt), encoding="utf-8")
    edition.verify_frozen(folder, results)
    (results / "21_why/pairs.csv").write_text("different analysis", encoding="utf-8")
    with pytest.raises(ValueError, match="matched-year receipt"):
        edition.verify_frozen(folder, results)
    receipt["groups"]["ladder"]["rungs"].append("L4")
    target.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="L0 through L3"):
        edition.verify_frozen(folder, results)
    receipt["fold_sha256"] = "prior spatial assignment"
    target.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="different spatial partition"):
        edition.verify_frozen(folder, results)


def test_submission_assets_rebuild_using_only_public_aggregates(tmp_path):
    sources = [ROOT / "report/main.tex", ROOT / "report/dsc.bib", ROOT / "report/build_before_presto.py",
               ROOT / "scripts/0_data/sentinel2_download/seasons.py",
               *ROOT.glob("report/sections/*.tex"), *ROOT.glob("report/artwork/*.png"),
               *ROOT.glob("src/cropyield/*.py"), *ROOT.glob("scripts/5_figures/*.py"),
               *ROOT.glob("scripts/6_tables/*.py")]
    stages = ("05_data", "06_folds", "11_first_ladder", "12_foundation_models", "21_why",
              "31_targets", "32_transfer_split", "33_why_centring", "34_tuning_checks",
              "35_cluster_check", "41_visit_lists")
    for stage in stages:
        directory = ROOT / "results" / stage
        sources.extend(p for p in directory.iterdir() if p.suffix in (".json", ".csv"))
    sources.extend(p for p in edition.FROZEN.rglob("*") if p.suffix in (".json", ".csv"))
    for path in sources:
        dest = tmp_path / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    stage = tmp_path / "build"
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8",
           "CROPYIELD_DATA": str(tmp_path / "no-database"), "PYTHONPATH": str(tmp_path / "src")}
    build = subprocess.run([sys.executable, "-B", "report/build_before_presto.py", "--assets-only",
                            "--build-dir", str(stage)], cwd=tmp_path, env=env, capture_output=True,
                           encoding="utf-8", errors="replace", timeout=300)
    assert build.returncode == 0, build.stdout + build.stderr
    expected = {"51_ladder.png", "53_where_the_skill_lies.png", "54_three_targets.png", "54_rq3_travel.png",
                "54_pooling_schematic.png", "54_why_centring.png", "54_tuning_sensitivity.png", "55_visit_lists.png"}
    assert {p.name for p in (stage / "figures").glob("*.png")} == expected
    assert {p.name for p in (stage / "charts/talk").rglob("*.png")} == expected
    for name in ["56_models.png", "56_rq2_design.png"]:
        assert (stage / "artwork" / name).read_bytes() == (ROOT / "report/artwork" / name).read_bytes()
    for name in ("tab_rq1", "tab_rq2", "tab_rq3", "tab_weakest", "paper_numbers"):
        assert (stage / "generated" / f"{name}.tex").stat().st_size > 100
