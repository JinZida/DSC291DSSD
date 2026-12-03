"""The layout of the repository: the run list, the numbers and the files agree, and no kept file names a file that
is not there.

Fast (no data is read). A script that loads another file by path fails only when it runs; these tests find it before.
"""
import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("[0-6]_*/*.py"))
# loaded by a script, never run alone
HELPERS = {"curation_optics.py", "figure_style.py", "ordinal_target.py", "visit_rules.py"}
KEPT = [*SCRIPTS, *sorted((ROOT / "src" / "cropyield").glob("*.py")), *sorted((ROOT / "tests").glob("*.py")),
        *sorted((ROOT / "notebook").glob("*.ipynb")), ROOT / "run_all.py", ROOT / "README.md"]
# the names from before the renumbering (old/RENUMBERED.csv): a kept file must not name them
OLD_NAMES = ["1_data", "2_rq1_value", "3_rq2_where", "4_rq3_travel", "5_rq4_use", "6_paper",
             "00b_clean_dataset", "00c_open_copy", "00d_pictures_table", "00e_spatial_folds", "01_data", "02_folds",
             "04_ladder", "07_foundation_models", "11_finetune", "11_finetune_gpu_run", "26_ladder", "32_finetune_facts",
             "08_why", "30_where", "06_targets", "20_transfer_split", "23_why_centring", "22_pool_heterogeneity",
             "15_size_matched", "21_objective_everywhere", "24_nonlinear_heads", "28_visit_lists", "25_why_figures",
             "27_ladder_figures", "29_visit_figures", "31_where_figures", "33_finetune_figures"]


def run_all():
    spec = importlib.util.spec_from_file_location("run_all", ROOT / "run_all.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_list():
    return [script for _, script, _, _ in run_all().STEPS]


def test_the_run_list_names_only_scripts_that_exist():
    for script in run_list():
        assert (ROOT / "scripts" / script).exists(), script


def test_every_script_is_in_the_run_list():
    listed = set(run_list())
    for path in SCRIPTS:
        if path.name in HELPERS:
            assert not path.name[:2].isdigit(), f"{path.name}: a helper has no number"
        else:
            assert path.relative_to(ROOT / "scripts").as_posix() in listed, f"{path.name} is in no stage of run_all.py"


def test_the_numbers_follow_the_order_of_the_run():
    """Number = digit of the stage folder + step, and the run list goes up in these numbers."""
    module = run_all()
    numbers = []
    for stage, script, _, _ in module.STEPS:
        folder, name = script.split("/")
        assert name[:2].isdigit() and name[0] == folder[0], f"{script}: the number does not start with the stage digit"
        assert folder[0] == str(module.STAGES.index(stage)), f"{script}: stage {stage} is not folder {folder}"
        numbers.append(int(name[:2]))
    assert numbers == sorted(numbers)


def test_the_words_of_the_run_list():
    module = run_all()
    how = {script: kind for _, script, _, kind in module.STEPS}
    laptop = module.choose([])
    assert laptop and all(how[script] == "run" for _, script, _, _ in laptop)
    assert all(how[script] == "gpu" for _, script, _, _ in module.choose(["gpu"]))
    assert [extra for _, _, extra, _ in module.choose(["37"])] == [["fit", "GB", "abroad"], ["fit", "GB", "home"],
                                                                 ["fit", "NN", "abroad"], ["fit", "NN", "home"], []]
    assert [script[:1] for _, script, _, _ in module.choose(["paper"])] == ["5"] * 5 + ["6"] * 5
    assert len(module.choose(["all"])) == sum(kind != "hand" for kind in how.values()) + 4      # piece 37 has 5 steps
    for words in (["99"], ["rq9"], ["01"]):                 # an unknown number, an unknown stage, an input step
        with pytest.raises(SystemExit):
            module.choose(words)


def test_each_results_folder_has_the_name_of_its_script():
    stems = {path.stem for path in SCRIPTS} | {"13_finetune_gpu_run", "figures"}
    for folder in (ROOT / "results").iterdir():
        if folder.is_dir():
            assert folder.name in stems, f"results/{folder.name} belongs to no script"


def test_the_saved_check_tables_have_the_column_names_of_the_code():
    """A check table (reproduce.csv) was written by the script of its folder: the script names each column."""
    scripts = {path.stem: path.read_text(encoding="utf-8") for path in SCRIPTS}
    tables = sorted((ROOT / "results").glob("*/reproduce.csv"))
    assert len(tables) >= 5
    for table in tables:
        with open(table, encoding="utf-8") as handle:
            for column in handle.readline().strip().split(","):
                assert column in scripts[table.parent.name], f"{table.parent.name}/reproduce.csv: column {column}"


def test_each_chart_of_the_paper_is_drawn_by_the_script_with_its_number():
    charts = sorted((ROOT / "report" / "figures").glob("*.png"))
    sections = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "report" / "sections").glob("*.tex"))
    included = set(re.findall(r"^[ \t]*\\includegraphics[^\n{]*\{figures/([\w.]+)\}", sections, flags=re.M))
    assert {chart.name for chart in charts} == included, "report/figures and the figures of the paper differ"
    for chart in charts:
        scripts = list((ROOT / "scripts" / "5_figures").glob(chart.name[:2] + "_*.py"))
        assert len(scripts) == 1 and chart.name in scripts[0].read_text(encoding="utf-8"), chart.name


def test_the_readme_names_every_script():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in SCRIPTS:
        assert path.name in readme, f"README.md does not name {path.name}"


def test_row_level_files_stay_out_of_git():
    """A file with one row per field (predictions, vectors, training runs) under results/ or old/ is ignored by git."""
    files = [path.relative_to(ROOT).as_posix() for folder in ("results", "old") for path in (ROOT / folder).rglob("*")
             if path.suffix in (".parquet", ".jsonl", ".npz", ".duckdb")]
    try:
        answer = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(files).encode(), cwd=ROOT,
                                capture_output=True, timeout=120)       # bytes: text mode would send Windows line ends
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("git is not there")
    if answer.returncode not in (0, 1):
        pytest.skip("not a git folder")
    open_to_git = sorted(set(files) - set(answer.stdout.decode().splitlines()))
    assert not open_to_git, f"git would take {len(open_to_git)} row-level files, for example {open_to_git[:3]}"


def test_each_file_that_a_script_loads_by_path_exists():
    load = re.compile(r"""(?:load_module|spec_from_file_location|load)\(\s*["'][\w.]+["']\s*,\s*["']([^"']+)["']""")
    found = 0
    for path in KEPT:
        for name in load.findall(path.read_text(encoding="utf-8")):
            found += 1
            assert (ROOT / name.removeprefix("../")).exists(), f"{path.name} loads {name}"
    assert found >= 10          # the pattern still matches the calls


def test_each_code_file_that_the_text_names_exists():
    named = re.compile(r"""(?<![\w/.])((?:scripts|src/cropyield|tests)/[\w/]+\.py)""")
    for path in KEPT:
        for name in named.findall(path.read_text(encoding="utf-8")):
            assert (ROOT / name).exists(), f"{path.name} names {name}"


def test_no_kept_file_names_the_old_layout():
    old = re.compile(r"(?<![\w/.])(?:crop|experiments|research_notes|checks|reports)/[\w ]+"
                     r"|(?<![A-Za-z0-9_])(?:" + "|".join(OLD_NAMES) + r")(?![A-Za-z0-9_])")
    for path in KEPT:
        if path.name == "test_layout.py":                   # this file holds the list of the old names
            continue
        hits = old.findall(path.read_text(encoding="utf-8"))
        assert not hits, f"{path.name} names {hits[:3]}"
