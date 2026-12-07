"""Run the scripts of the paper in order. Each script reads the saved results of the ones before it.

    python run_all.py --list          print the order and stop
    python run_all.py                 the full development run, including Presto fine-tuning
    python run_all.py rq2 paper       only these stages
    python run_all.py talk            presentation versions of the current figures
    python run_all.py 14 22           only these pieces (the number at the start of the file name)
    python run_all.py gpu             only the GPU steps: pieces 13 and 15
    python run_all.py all             every step in order, the GPU steps too
    python run_all.py audit           verify the field IDs, folds and Presto provenance of the completed run
    python run_all.py pdf             render the manuscript from the generated tables and figures
    python run_all.py interim         build the sendable frozen-model edition
    python run_all.py finalize        verify completed fits and regenerate the full paper and talk figures

Stages: data, rq1, rq2, rq3, rq4, figures, tables. The word paper = figures and tables.
The number of a script = the digit of its stage + its step. The order of the numbers is the order of the run:
    0x data (Section 3)   1x RQ1 (5.1)   2x RQ2 (5.2)   3x RQ3 (5.3)   4x RQ4 (5.4)   5x figures   6x tables

"gpu" steps need a Python with torch. Every model uses the same frozen development IDs.
The full team database is the one input data file. The freeze and the pretrained Presto
checkpoint supply the protocol and model weights. Zida fold 0 stays sealed.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
STAGES = ["data", "rq1", "rq2", "rq3", "rq4", "figures", "tables"]

# (stage, script, command-line arguments, execution requirement)
STEPS = [
    ("data", "0_data/01_clean_dataset.py", [], "run"),
    ("data", "0_data/03_pictures_table.py", [], "run"),
    ("data", "0_data/04_spatial_folds.py", ["--check"], "run"),
    ("data", "0_data/05_data.py", [], "run"),
    ("data", "0_data/06_folds.py", [], "run"),
    ("rq1", "1_rq1_value/11_first_ladder.py", [], "run"),
    ("rq1", "1_rq1_value/12_foundation_models.py", [], "run"),
    ("rq1", "1_rq1_value/13_finetune.py", [], "gpu"),                   # resumable, split-bound Presto fits
    ("rq1", "1_rq1_value/14_ladder.py", [], "run"),                     # requires the matching fine-tuning run
    ("rq1", "1_rq1_value/15_finetune_facts.py", [], "gpu"),             # the recipe is read from the code: needs torch
    ("rq2", "2_rq2_where/21_why.py", [], "run"),
    ("rq2", "2_rq2_where/22_where.py", [], "run"),
    ("rq3", "3_rq3_travel/31_targets.py", [], "run"),
    ("rq3", "3_rq3_travel/32_transfer_split.py", [], "run"),
    ("rq3", "3_rq3_travel/33_why_centring.py", [], "run"),
    ("rq3", "3_rq3_travel/34_tuning_checks.py", [], "run"),
    ("rq3", "3_rq3_travel/35_cluster_check.py", [], "run"),
    ("rq4", "4_rq4_use/41_visit_lists.py", [], "run"),
    ("figures", "5_figures/51_ladder_figures.py", ["paper"], "run"),
    ("figures", "5_figures/52_finetune_figures.py", ["paper"], "run"),
    ("figures", "5_figures/53_where_figures.py", ["paper"], "run"),
    ("figures", "5_figures/54_why_figures.py", ["paper"], "run"),
    ("figures", "5_figures/55_visit_figure.py", ["paper"], "run"),
    ("tables", "6_tables/61_make_model_tables.py", [], "run"),
    ("tables", "6_tables/62_make_rq1_table.py", [], "run"),
    ("tables", "6_tables/63_make_rq2_tables.py", [], "run"),
    ("tables", "6_tables/64_make_rq3_table.py", [], "run"),
    ("tables", "6_tables/65_make_rq4_table.py", [], "run"),
    ("tables", "6_tables/66_make_data_table.py", [], "run"),
    ("tables", "6_tables/67_paper_numbers.py", [], "run"),
]


def number_of(script):
    return Path(script).name.split("_")[0]


def choose(words):
    """The steps that these words ask for, in the order of the list. An unknown word stops the run."""
    words = [word for part in words for word in (["figures", "tables"] if part == "paper" else [part])]
    numbers = {number_of(script) for _, script, _, _ in STEPS}
    if not words:
        words = ["all"]
    unknown = [word for word in words if word not in STAGES + ["gpu", "all", "talk"] and word not in numbers]
    if unknown:
        sys.exit(f"unknown word: {' '.join(unknown)}. Use a stage ({', '.join(STAGES)}, paper, talk), a piece number, gpu or all.")
    chosen = []
    for step in STEPS:
        stage, script, _, how = step
        named = number_of(script) in words
        if named or "all" in words or stage in words or (how == "gpu" and "gpu" in words):
            chosen.append(step)
        if stage == "figures" and "talk" in words:
            chosen.append((stage, script, ["talk"], how))
    return chosen


def included_figures(report):
    """Read figure references from main.tex and the manuscript sections it actually includes."""
    graphics = r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{((?:figures|supplement)/[\w.-]+\.png)\}"
    sections = [report / "main.tex"]
    seen = set()
    figures = set()
    while sections:
        path = sections.pop()
        if path in seen:
            continue
        seen.add(path)
        source = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(encoding="utf-8"))
        figures.update(re.findall(graphics, source))
        for name in re.findall(r"\\(?:input|include)\s*\{([^{}]+)\}", source):
            child = (report / name).with_suffix(".tex")
            if child.is_file() or not name.startswith("generated/"):  # figure-only runs can precede table generation
                sections.append(child)
    return sorted(figures)


def paper_figures(pieces=None):
    """Publish the included charts drawn by the selected pieces, including on a clean checkout."""
    made = ROOT / "results" / "figures" / "paper"
    report = ROOT / "report"
    targets = [report / name for name in included_figures(report)
               if pieces is None or number_of(name) in pieces]
    for target in targets:
        if not (made / target.name).is_file():
            raise FileNotFoundError(f"Manuscript figure was not generated: {made / target.name}")
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(made / target.name, target)


def compile_report():
    commands = [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                ["bibtex", "main"]]
    source = ROOT / "report"
    (ROOT / "tmp").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "tmp", prefix="paper-") as scratch:
        build = Path(scratch) / "report"
        shutil.copytree(source, build, ignore=shutil.ignore_patterns("*.aux", "*.blg", "*.bbl", "*.out",
                                                                     "*.log", "main.pdf", "submission_before_presto.pdf"))
        for command in [*commands, commands[0], commands[0]]:
            subprocess.run(command, cwd=build, check=True)
        log = (build / "main.log").read_text(encoding="utf-8", errors="replace")
        if "There were undefined references" in log or "There were undefined citations" in log:
            raise ValueError("The newly compiled paper has unresolved references")
        (build / "main.pdf").replace(source / "main.pdf")


if __name__ == "__main__":
    words = sys.argv[1:]
    if words == ["--list"]:
        note = {"run": "", "gpu": "      (GPU Python)"}
        for stage, script, extra, how in STEPS:
            print(f"{stage:8s}scripts/{script} {' '.join(extra)}".rstrip() + note[how])
        sys.exit(0)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    env.setdefault("MPLBACKEND", "Agg")       # figure scripts write PNGs, including on a headless checkout
    complete = not words or "all" in words
    if words == ["interim"]:
        subprocess.run([sys.executable, "-B", str(ROOT / "report/build_before_presto.py")],
                       cwd=ROOT, env=env, check=True)
        sys.exit(0)
    if words == ["pdf"]:
        compile_report()
        sys.exit(0)
    if words == ["audit"]:
        subprocess.run([sys.executable, "-B", "-m", "cropyield.verify_run"], cwd=ROOT, env=env, check=True)
        sys.exit(0)
    finalize = words == ["finalize"]
    if finalize:
        subprocess.run([sys.executable, "-B", "-m", "cropyield.verify_run"], cwd=ROOT, env=env, check=True)
        chosen = choose(["paper", "talk"])
    else:
        chosen = choose((words or ["all"]) + (["talk"] if complete and "talk" not in words else []))
    for stage, script, extra, how in chosen:
        print("running", script, *extra, flush=True)
        subprocess.run([sys.executable, "-B", f"scripts/{script}", *extra], cwd=ROOT, env=env, check=True)
    figure_pieces = {number_of(script) for stage, script, extra, _ in chosen if stage == "figures" and "paper" in extra}
    if figure_pieces:
        paper_figures(figure_pieces)
        print("Paper charts copied to report/figures")
    if complete:
        subprocess.run([sys.executable, "-B", "-m", "cropyield.verify_run"], cwd=ROOT, env=env, check=True)
    if finalize or complete:
        subprocess.run([sys.executable, "-B", "notebook/check_by_hand.py", "malawi_2023", "1"],
                       cwd=ROOT, env=env, check=True)
        compile_report()
        subprocess.run([sys.executable, "-B", "report/export_overleaf.py", "--full"], cwd=ROOT, env=env, check=True)
