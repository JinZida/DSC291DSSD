"""The editable author files and their dependencies travel with the selected paper edition."""
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
import export_overleaf as export


@pytest.mark.parametrize("frozen,expected", [(True, "ABC"), (False, "ACD")])
def test_text_only_edition_resolves_inline_and_empty_branches(frozen, expected):
    src = r"A\ifdefined\FrozenResults B\fi C\ifdefined\FrozenResults\else D\fi"
    assert export.select_edition(src, frozen).replace(" ", "") == expected
    with pytest.raises(ValueError, match="Unclosed"):
        export.select_edition(r"\ifdefined\FrozenResults unfinished", frozen)


@pytest.mark.parametrize("frozen", [True, False])
def test_project_preserves_author_files_and_binds_the_correct_rung(tmp_path, frozen):
    root = tmp_path / "project"
    export.write_sources(root, frozen)
    assert (root / "related-work.tex").is_file() and (root / "data.tex").is_file()
    assert {p.name for p in (root / "florian").iterdir()} == {"methods.tex", "rq3-4.tex", "appendix.tex"}
    tex = (root / "rq1-2.tex").read_text(encoding="utf-8")
    assert ("52_finetune_curves.png" in tex) == (not frozen)
    assert (r"\StudyNumber{pfRMSE}" in tex) == (not frozen)
    sources = "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.tex"))
    assert r"\ifdefined\FrozenResults" not in sources
    assert r"\input{sections/" not in sources and r"\input{florian/rq3-4}" in sources
    assert r"\input{generated/tab_penalty_by_survey}" in sources
    assert all("figures/" + name in sources for name in [*export.AUTHOR_CHARTS, *export.SCHEMATICS])
    bib = (root / "dsc.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\s*\{\s*([^,]+)", bib))
    refs = {key.strip() for group in re.findall(r"\\cite\w*\{([^}]+)\}", sources) for key in group.split(",")}
    assert refs <= keys


def test_export_follows_only_active_nested_inputs(tmp_path):
    project = tmp_path / "project"
    figures = tmp_path / "figures"
    tables = tmp_path / "tables"
    for folder in [project, tables, figures]:
        folder.mkdir()
    (project / "main.tex").write_text("\\input{generated/table}\n% \\input{draft}\n", encoding="utf-8")
    (tables / "table.tex").write_text(r"\includegraphics[width=\linewidth]{figures/result.png}", encoding="utf-8")
    (figures / "result.png").write_bytes(b"figure")
    (figures / "unused.png").write_bytes(b"unused")
    export.collect_assets(project, figures, tables)
    assert sorted(p.name for p in (project / "figures").iterdir()) == ["result.png"]
    (tables / "table.tex").write_text(r"\input{missing}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        export.collect_assets(project, figures, tables)


def test_tex_and_figure_downloads_keep_the_full_project_paths(tmp_path):
    project = tmp_path / "project"
    files = {"main.tex": b"main", "florian/appendix.tex": b"appendix", "generated/table.tex": b"table",
             "figures/result.png": b"figure", "dsc.bib": b"references"}
    for name, content in files.items():
        path = project / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    export.split_upload(project, tmp_path)
    with ZipFile(tmp_path / "figures.zip") as figures, ZipFile(tmp_path / "tex-sources.zip") as tex:
        assert set(figures.namelist()) == {"figures/result.png"}
        assert set(tex.namelist()) == set(files) - set(figures.namelist())
        for archive in (figures, tex):
            assert all(archive.read(n) == files[n] for n in archive.namelist())
