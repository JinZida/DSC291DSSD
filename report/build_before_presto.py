"""Build the separately named submission edition from completed frozen-model and transfer results.

    python report/build_before_presto.py
    python report/build_before_presto.py --assets-only --build-dir tmp/frozen-review

Only the authenticated frozen ladder supplies RQ1 and RQ2. RQ3 and RQ4 use the same
outputs and manuscript as the full edition. No source image or table is taken from a
previous PDF build.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cropyield import data


RESULTS = ROOT / "results"
REPORT = ROOT / "report"
RUNGS = ["L0", "L1", "L2", "L3"]
FROZEN = RESULTS / "12_foundation_models/frozen_only"


def load(filename):
    path = next((ROOT / "scripts").glob(f"*/{filename}"))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen(folder, results):
    """The figures and tables use only published outputs for the pinned four-rung analysis."""
    receipt = json.loads((folder / "fold_receipt.json").read_text(encoding="utf-8"))
    if receipt["fold_protocol"] != data.FOLD_PROTOCOL or receipt["fold_sha256"] != data.FOLD_SHA256:
        raise ValueError("The frozen-only results use a different spatial partition")
    needed = {"ladder": ["14_ladder/metrics.csv", "14_ladder/steps.csv", "14_ladder/pooled.csv"],
              "where": ["22_where/pooled.csv", "22_where/pooled_steps.csv", "22_where/between_minus_inside.csv", "22_where/ceiling.csv",
                        "22_where/same_pictures.csv"],
              "wrong_year": ["22_where/wrong_year_pooled.csv"]}
    for name, paths in needed.items():
        group = receipt["groups"].get(name, {})
        if name != "wrong_year" and group.get("rungs") != RUNGS:
            raise ValueError(f"The frozen-only {name} group must contain L0 through L3")
        for path in paths:
            if group.get("outputs", {}).get(path) != digest(folder / path):
                raise ValueError(f"The frozen-only {name} receipt does not match {path}")
    inputs = receipt["groups"]["wrong_year"]["inputs"]
    for name in ("wrong_year.csv", "pairs.csv"):
        path = Path("21_why") / name
        if inputs.get(f"results/{path.as_posix()}") != digest(results / path):
            raise ValueError(f"The matched-year receipt does not match {path}")
    for name in ("11_first_ladder", "12_foundation_models"):
        path = Path(name) / "metrics.csv"
        if receipt["groups"]["ladder"]["inputs"].get(f"results/{path.as_posix()}") != digest(results / path):
            raise ValueError(f"The frozen-model receipt does not match {path}")


def manuscript_numbers(folder):
    source = load("67_paper_numbers.py")
    ladder = folder / "14_ladder"
    metrics = source.keyed(ladder / "metrics.csv", "arm", "data_set")
    counts = pd.read_csv(RESULTS / "05_data/dataset_counts.csv").query("role == 'scored'").set_index("data_set")
    for arm in RUNGS:
        scored = metrics.loc[arm, "n_fields"]
        if set(scored.index) != set(counts.index) or not scored.equals(counts.open.reindex(scored.index)):
            raise ValueError(f"Field counts in the {arm} scores differ from the scored development cohort")
    median = metrics.groupby(level="arm").r2.median()
    steps = source.keyed(ladder / "pooled.csv", "a", "b")
    values = {key: source.number(median[arm], 2)
              for arm, key in zip(RUNGS, ("placeR", "yearR", "spectralR", "topR"))}
    values.update(spectralRMSE=source.interval(steps.loc[("L2", "L1")], "percent", 1),
                  frozenRMSE=source.interval(steps.loc[("L3", "L2")], "percent", 1))
    side_path = ladder / "side_pooled.csv"
    receipt = json.loads((folder / "members_source.json").read_text(encoding="utf-8"))
    if (receipt["fold_sha256"] != data.FOLD_SHA256
            or receipt["outputs"].get("14_ladder/side_pooled.csv") != digest(side_path)):
        raise ValueError("The annual and seasonal group results do not match the frozen spatial run")
    side = source.keyed(side_path, "a", "b")
    values["seasonalRMSE"] = source.interval(side.loc[("L3s", "L2")], "percent", 1)
    values["annualRMSE"] = source.interval(side.loc[("L3a", "L2")], "percent", 1)
    values.update(source.where_numbers(folder, top_arm="L3"))
    for compute in (source.cohort_numbers, source.transfer_numbers, source.tuning_numbers,
                    source.country_weight_numbers, source.visit_numbers):
        values.update(compute(RESULTS))
    if values["eligibleVisits"] != values["visitFields"]:
        raise ValueError("The visit-list field count differs from the fold coverage audit")
    return values


def make_tables(out, folder, values):
    out.mkdir(parents=True, exist_ok=True)
    load("67_paper_numbers.py").write_numbers(values, out / "paper_numbers.tex")
    t = load("61_make_model_tables.py")
    t.OUT = out
    heads = pd.read_csv(RESULTS / "12_foundation_models/metrics.csv")
    baseline = pd.read_csv(RESULTS / "11_first_ladder/metrics.csv")
    members = pd.concat([heads[(heads.run == "new") & heads.arm.isin(t.ORDER)],
                         baseline[(baseline.run == "new") & (baseline.arm == "M")]], ignore_index=True)
    if members.duplicated(["data_set", "arm"]).any() or set(members.arm) != {*t.ORDER, "M"}:
        raise ValueError("Expected a single observed score for each available frozen member and survey")
    t.table_models(members)
    t = load("62_make_rq1_table.py")
    t.RESULTS, t.OUT = folder / "14_ladder", out / "tab_rq1.tex"
    t.main(rungs=RUNGS)
    t = load("63_make_rq2_tables.py")
    t.OUT = out
    where = folder / "22_where"
    t.table_where(pd.read_csv(folder / "14_ladder/metrics.csv"), pd.read_csv(where / "pooled.csv"), top_arm="L3")
    t.table_ceiling(pd.read_csv(where / "ceiling.csv"), top_arm="L3")
    t.table_wrong_year(pd.read_csv(RESULTS / "21_why/wrong_year.csv"), pd.read_csv(RESULTS / "21_why/pairs.csv"),
                       pd.read_csv(where / "wrong_year_pooled.csv"))
    for filename, destination in [("64_make_rq3_table.py", out), ("65_make_rq4_table.py", out / "tab_weakest.tex"),
                                  ("66_make_data_table.py", out / "tab_data.tex")]:
        t = load(filename)
        t.OUT = destination
        t.main()


def make_figures(stage, folder, mode):
    # The established chart modules choose their paper/talk wording while they are imported.
    args = sys.argv
    try:
        sys.argv = [args[0], mode]
        ladder = load("51_ladder_figures.py")
        where = load("53_where_figures.py")
        travel = load("54_why_figures.py")
        visits = load("55_visit_figure.py")
    finally:
        sys.argv = args
    out = stage / "charts"
    for style in [ladder.F, where.F, travel.F, visits.F]:
        style.OUT = out if mode == "paper" else out / "talk"
    a, b = folder / "14_ladder", folder / "22_where"
    ladder.fig_ladder(pd.read_csv(a / "metrics.csv"), pd.read_csv(a / "steps.csv"),
                      pd.read_csv(a / "pooled.csv"), rungs=RUNGS, side=pd.read_csv(a / "side_pooled.csv"))
    where.save(where.fig_where(b, a, RUNGS), "53_where_the_skill_lies.png",
               "Where the frozen stack explains yield variation",
               "Four spatial development folds. Signed contributions sum to the held-out R². "
               "The wrong-year comparison uses the same fields and calendar months.")
    travel.draw_all(pd.read_csv(b / "pooled.csv"), local_arm="L3")
    visits.draw(pd.read_csv(RESULTS / "41_visit_lists/paired.csv"), pd.read_csv(RESULTS / "41_visit_lists/recall.csv"), mode)
    return out / mode


def compile_pdf(stage):
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "before_presto.tex"]
    for name, call in [("latex-1", command), ("references", ["bibtex", "before_presto"]),
                       ("latex-2", command), ("latex-3", command)]:
        with (stage / f"{name}.txt").open("w", encoding="utf-8") as output:
            subprocess.run(call, cwd=stage, stdout=output, stderr=subprocess.STDOUT, check=True)
    log = (stage / "before_presto.log").read_text(encoding="utf-8", errors="replace")
    if any(s in log for s in ("There were undefined", "multiply defined", "Label(s) may have changed",
                              "Undefined result", "Missing character:")):
        raise ValueError(f"The final LaTeX pass has manuscript warnings. See {stage / 'before_presto.log'}")
    return stage / "before_presto.pdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-only", action="store_true", help="prepare the edition in the build directory")
    parser.add_argument("--build-dir", type=Path, help="directory for this edition's source, figures and render logs")
    args = parser.parse_args()
    os.chdir(ROOT)
    verify_frozen(FROZEN, RESULTS)
    values = manuscript_numbers(FROZEN)
    if args.build_dir is None:
        (ROOT / "tmp").mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix="before-presto-", dir=ROOT / "tmp"))
    else:
        stage = args.build_dir.resolve()
        stage.mkdir(parents=True, exist_ok=True)
    print(f"Building the pre-Presto edition in {stage}", flush=True)
    for name in ["main.tex", "dsc.bib"]:
        shutil.copy2(REPORT / name, stage / name)
    for name in ["sections", "artwork"]:
        shutil.copytree(REPORT / name, stage / name, dirs_exist_ok=True)
    (stage / "before_presto.tex").write_text(
        "\\def\\FrozenResults{1}\n\\input{main}\n", encoding="utf-8")
    make_tables(stage / "generated", FROZEN, values)
    shutil.copytree(make_figures(stage, FROZEN, "paper"), stage / "figures", dirs_exist_ok=True)
    talk = make_figures(stage, FROZEN, "talk")
    if not args.assets_only:
        pdf = compile_pdf(stage)
        destination = REPORT / "submission_before_presto.pdf"
        temporary = destination.with_suffix(".new.pdf")
        shutil.copy2(pdf, temporary)
        temporary.replace(destination)
        shutil.copytree(talk, RESULTS / "figures/talk_before_presto", dirs_exist_ok=True)
        print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
