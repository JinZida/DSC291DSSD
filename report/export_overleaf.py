"""Package an editable Overleaf project and compile the exact uploaded source.

    python report/export_overleaf.py           # authenticated four-rung edition
    python report/export_overleaf.py --full    # after the verified fine-tuned paper build
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

import build_before_presto as edition


REPORT, ROOT = edition.REPORT, edition.ROOT
EDITION = re.compile(r"\\ifdefined\\FrozenResults\b(.*?)\\fi\b", re.DOTALL)
SOURCES = {"00_abstract": "abstract", "01_introduction": "introduction", "02_related": "related-work",
           "03_data": "data", "04_methods": "methods", "06_conclusion": "conclusion", "07_appendix": "appendix"}
AUTHOR_CHARTS = {"56_rq1_results.png": "51_ladder.png", "56_rq2_results.png": "53_where_the_skill_lies.png"}
SCHEMATICS = {"56_models.png", "56_rq2_design.png"}


def select_edition(source, frozen):
    """Export ordinary, editable TeX. The manuscript's edition blocks contain no nested conditionals."""
    def select(match):
        inside = match.group(1)
        if re.search(r"\\if[a-zA-Z@]*\b", inside):
            raise ValueError("Nested manuscript edition conditional")
        branches = re.split(r"\\else\b", inside)
        if len(branches) > 2:
            raise ValueError("More than one alternative in manuscript edition block")
        return branches[0] if frozen else (branches[1] if len(branches) == 2 else "")
    out = EDITION.sub(select, source)
    if r"\ifdefined\FrozenResults" in out:
        raise ValueError("Unclosed manuscript edition conditional")
    return out


def split_before(source, marker):
    if source.count(marker) != 1:
        raise ValueError(f"Expected one manuscript boundary at {marker!r}")
    head, tail = source.split(marker)
    return head, marker + tail


def write_sources(project, frozen):
    """Keep one file per coauthor contribution; place Florian's three editable sections together."""
    def write(name, source):
        path = project / (name + ".tex")
        path.parent.mkdir(parents=True, exist_ok=True)
        for author_name, generated_name in AUTHOR_CHARTS.items():
            source = source.replace("figures/" + generated_name, "figures/" + author_name)
        for schematic in SCHEMATICS:
            source = source.replace("artwork/" + schematic, "figures/" + schematic)
        path.write_text(select_edition(source, frozen).strip() + "\n", encoding="utf-8")

    main = (REPORT / "main.tex").read_text(encoding="utf-8")
    for key, name in SOURCES.items():
        source = (REPORT / "sections" / (key + ".tex")).read_text(encoding="utf-8")
        if name in ("methods", "appendix"):
            boundary = (r"\subsection{RQ3. Training for transfer across countries}" if name == "methods"
                        else r"\subsection*{F\quad Visit lists per survey (RQ4)}")
            head, tail = split_before(source, boundary)
            write("florian/" + name, tail)
            source = head + "\\input{florian/" + name + "}\n"
        write(name, source)
        main = main.replace("\\input{sections/" + key + "}", "\\input{" + name + "}")
    results = (REPORT / "sections/05_results.tex").read_text(encoding="utf-8")
    intro, florian = split_before(results, r"\subsection{RQ3 Travel}")
    write("florian/rq3-4", florian)
    write("rq1-2", (REPORT / "sections/rq1-2.tex").read_text(encoding="utf-8"))
    results = intro.replace(r"\input{sections/rq1-2}", r"\input{rq1-2}") + "\\input{florian/rq3-4}"
    main = "% Compile this Overleaf edition at main.tex with pdfLaTeX and BibTeX.\n" + main
    write("main", main.replace(r"\input{sections/05_results}", results))
    shutil.copyfile(REPORT / "dsc.bib", project / "dsc.bib")


def collect_assets(project, figures, generated):
    """Follow visible TeX inputs and package only the files actually needed to build this edition."""
    seen, todo = set(), [Path("main.tex")]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = project / name
        if name.parent == Path("generated"):
            path.parent.mkdir(exist_ok=True)
            shutil.copyfile(generated / name.name, path)
        source = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(encoding="utf-8"))
        for inp in re.findall(r"\\input\{([\w/.-]+)\}", source):
            todo.append(Path(inp).with_suffix(".tex"))
        for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([\w.-]+)\}", source):
            (project / "figures").mkdir(exist_ok=True)
            source_fig = REPORT / "artwork" / fig if fig in SCHEMATICS else figures / AUTHOR_CHARTS.get(fig, fig)
            shutil.copyfile(source_fig, project / "figures" / fig)


def compile_upload(project, build):
    """Compile an extracted ZIP without access to repository-relative LaTeX sources."""
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    for name, cmd in [("pass1", command), ("references", ["bibtex", "main"]), ("pass2", command), ("pass3", command)]:
        with (build / f"{name}.txt").open("w", encoding="utf-8") as out:
            process = subprocess.run(cmd, cwd=project, stdout=out, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"{name} failed: {(build / (name + '.txt')).read_text(errors='replace')[-2200:]}")
    log = (project / "main.log").read_text(encoding="utf-8", errors="replace")
    if any(s in log for s in ("There were undefined", "multiply defined", "Label(s) may have changed",
                              "Undefined result", "Missing character:")):
        raise ValueError("Unresolved manuscript reference or missing character in the packaged PDF")
    return project / "main.pdf"


def split_upload(project, directory):
    """The two partial uploads keep the same relative paths as the complete Overleaf project."""
    for name, suffixes in [("figures.zip", {".png"}), ("tex-sources.zip", {".tex", ".bib"})]:
        with ZipFile(directory / name, "w", compression=ZIP_DEFLATED) as bundle:
            for path in sorted(project.rglob("*")):
                if path.is_file() and path.suffix in suffixes:
                    bundle.write(path, path.relative_to(project).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="export the verified complete fine-tuning run")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    name = "full" if args.full else "before-presto"
    (ROOT / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="overleaf-", dir=ROOT / "tmp") as staging:
        stage = Path(staging)
        if args.full:
            receipt = json.loads((edition.RESULTS / "unified_run.json").read_text(encoding="utf-8"))
            if receipt["fold_sha256"] != edition.data.FOLD_SHA256:
                raise ValueError("The completed run used another spatial assignment")
            numbers = edition.load("67_paper_numbers.py")
            numbers.OUT = stage / "checked_numbers.tex"
            numbers.main()
            generated, figures = REPORT / "generated", edition.RESULTS / "figures/paper"
            if numbers.OUT.read_bytes() != (generated / "paper_numbers.tex").read_bytes():
                raise ValueError("Regenerate the verified paper assets before exporting the complete edition")
        else:
            edition.verify_frozen(edition.FROZEN, edition.RESULTS)
            generated = stage / "generated"
            edition.make_tables(generated, edition.FROZEN, edition.manuscript_numbers(edition.FROZEN))
            figures = edition.make_figures(stage, edition.FROZEN, "paper")

        project = stage / "project"
        write_sources(project, frozen=not args.full)
        collect_assets(project, figures, generated)
        archive = stage / "maize-yield-overleaf.zip"
        contents = sorted(p for p in project.rglob("*") if p.is_file())
        fingerprint = hashlib.sha256()
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for path in contents:
                relative = path.relative_to(project).as_posix()
                fingerprint.update(relative.encode() + b"\0" + bytes.fromhex(edition.digest(path)))
                bundle.write(path, relative)
        extracted = stage / "from-zip"
        with ZipFile(archive) as bundle:
            bundle.extractall(extracted)
        pdf = compile_upload(extracted, stage)
        tuning = edition.RESULTS / "34_tuning_checks"
        grid = pd.read_csv(tuning / "fixed_lambda.csv")
        grid = grid.query("weight_rule == 'spatial' and metric == 'rank_inside' and arm == 'C-T'")
        grid[["data_set", "alpha", "value", "low", "high"]].to_csv(stage / "ridge-penalties.csv", index=False)
        shutil.copyfile(tuning / "country_weights.csv", stage / "source-country-stack-weights.csv")
        supplements = ["ridge-penalties.csv", "source-country-stack-weights.csv"]
        for filename in supplements:
            fingerprint.update(filename.encode() + b"\0" + bytes.fromhex(edition.digest(stage / filename)))
        destination = ROOT / "output/overleaf" / (name + "-" + fingerprint.hexdigest()[:10])
        if not destination.exists():
            release = stage / "release"
            release.mkdir()
            shutil.copytree(project, release / "project")
            shutil.copyfile(archive, release / archive.name)
            shutil.copyfile(pdf, release / "maize-yield.pdf")
            for filename in supplements:
                shutil.copyfile(stage / filename, release / filename)
            split_upload(project, release)
            destination.parent.mkdir(parents=True, exist_ok=True)
            release.rename(destination)
        print(f"Verified {len(contents)} files. Overleaf ZIP, TeX, figures, PDF and sensitivity estimates: {destination}")


if __name__ == "__main__":
    main()
