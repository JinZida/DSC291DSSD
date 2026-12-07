"""Rebuild the public report assets with only the source and saved aggregate results."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_paper_and_talk_build_from_aggregates_without_the_archive(tmp_path):
    sources = [ROOT / "run_all.py", ROOT / "report/main.tex", *ROOT.glob("report/sections/*.tex"),
               *ROOT.glob("src/cropyield/*.py"), *ROOT.glob("scripts/**/*.py")]
    aggregates = [p for p in ROOT.glob("results/*/*")
                  if p.suffix in {".csv", ".json"} and p.parent.name != "13_finetune_gpu_run"]
    for source in sources + aggregates:
        dest = tmp_path / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)

    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    env.pop("CROPYIELD_FINETUNE_SOURCE", None)
    completed = subprocess.run(
        [sys.executable, "-B", "run_all.py", "paper", "talk"], cwd=tmp_path, env=env,
        capture_output=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    sections = "\n".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("report/sections/*.tex"))
    figures = set(re.findall(r"^\s*\\includegraphics[^\n{]*\{figures/([\w.]+)\}", sections, re.M))
    tables = set(re.findall(r"^\s*\\input\{generated/(\w+)\}", sections, re.M))
    assert "54_three_targets.png" in figures and "tab_rq3" in tables
    for folder in ("report/figures", "results/figures/paper", "results/figures/talk"):
        assert {p.name for p in (tmp_path / folder).glob("*.png")} == figures
    for name in figures:
        image = (tmp_path / "report/figures" / name).read_bytes()
        assert image.startswith(b"\x89PNG") and image == (tmp_path / "results/figures/paper" / name).read_bytes()
    numbers = (tmp_path / "report/generated/paper_numbers.tex").read_text(encoding="utf-8")
    cited = set(re.findall(r"\\StudyNumber\{(\w+)\}", sections))
    definitions = set(re.findall(r"\\csname result@(\w+)\\endcsname", numbers))
    assert cited and cited <= definitions
    assert numbers == (ROOT / "report/generated/paper_numbers.tex").read_text(encoding="utf-8")
    for name in tables:
        table = f"report/generated/{name}.tex"
        assert (tmp_path / table).read_text(encoding="utf-8") == (ROOT / table).read_text(encoding="utf-8")
