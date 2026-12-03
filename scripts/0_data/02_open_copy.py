"""02  Make the open copy of the data file: the main tables, with the label of each locked row blank.

Reads  data/team_data_full_v1.duckdb (or --source).
Writes data/team_data_open_v1.duckdb (or --target); refuses to overwrite it without --overwrite.
Run from the repository folder (C:/Dev/DSC291DSSD):
    python scripts/0_data/02_open_copy.py [--target data/some_other.duckdb] [--overwrite]    (a few minutes)

Copied from old/archive/clean_build_28nov/scripts/make_open_copy.py (main) and
old/archive/clean_build_28nov/src/cropyield/data/open_copy.py (everything else), unchanged. Only the
glue of one file changed: the names of the two files (from cropyield.data.loader) are here, and the
repository folder comes from this file. The table open_copy_info holds the time of the run, so it
differs from run to run.

Why: the source file holds the yield of the locked rows in eight tables. A lock function in a
loader guards one of them. A copy without those values guards all of them: no model, notebook or
query can read a value that is not there. The copy is also the only file that may go to Colab.

How: DuckDB copies the tables inside one SQL session. The locked yields never enter Python.
The raw pass archive (schemas ``raw_v1`` and ``raw_oaf5``) is left out: it holds the labels again,
and no piece of the build needs it.

What is blank for a locked row: the yield, the raw yield, the note on a zero yield and the label
status. Its exclusion reason is made neutral when the reason comes from the yield (a zero, no
yield, a yield above 15 t/ha, a wrong yield formula). The table ``funnel_counts`` keeps the
count of each reason over all rows, with these four reasons as one line: apart, a count minus
the open rows would tell the reason of single locked rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb

OPEN_COPY_NAME = "team_data_open_v1.duckdb"            # from cropyield/data/loader.py
SOURCE_NAME = "team_data_full_v1.duckdb"               # from cropyield/data/loader.py


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


BLANKED = ("yield_raw", "yield_t_ha", "zero_evidence", "label_status")   # label values of a row
LABEL_REASONS = ("zimbabwe_2024_zero", "no_yield", "yield_formula_mismatch", "yield_above_15_t_ha")
NEUTRAL_REASON = "label_rule"            # a locked row that was left out for a reason of its label
INFO_TABLE = "open_copy_info"

README = (
    "THE OPEN COPY of the team data file. It is the only file that the code reads, and the only one for Colab.",
    "Open: duckdb.connect('team_data_open_v1.duckdb', read_only=True), or cropyield.data.loader.load_fields().",
    "",
    "WHAT IS DIFFERENT FROM THE SOURCE FILE (team_data_full_v1.duckdb)",
    "- labels: for each locked row the yield, the raw yield, the zero note and the label status are blank. An",
    "  exclusion reason that comes from the yield is 'label_rule' on a locked row.",
    "- funnel_counts: rows per data set, keep flag and exclusion reason, counted on ALL rows. The four reasons",
    "  that come from the yield are one line ('label_rule').",
    "- The raw pass archive (schemas raw_v1, raw_oaf5) is not here: it holds the labels a second time.",
    "- label_measurements: the single crop cuts (the two boxes of a field), only of rows that are not locked.",
    "- open_copy_info: when the copy was made, from which file (SHA-256), and its counts.",
    "",
    "THE LOCK",
    "- locked = sealed test rows (fold 0 and 2 km around it). Their labels are not in this file.",
    "- The lock of a kept row is the table folds (36,232 rows, the folds of the paper). folds_all is the wider",
    "  lock for a row that is not kept; a cleaning that ADDS rows to the kept ones must use folds_all.",
    "- To test fold k (1-4): train on not locked and fold <> k and not gap_k; test on fold = k and not locked.",
    "- A cleaning changes the training rows only. Never print a yield mean over all rows.",
    "",
    "UNCHANGED TABLES: folds, folds_all, monthly_clearest, monthly_median, emb_*, extra_*, coverage, sources.",
    "monthly_clearest: which_year = 'this_season' (use this) or 'previous_year'; status = 'clear' for a clear month.",
    "emb_*: use only rows with embedded = true. emb_mosaiks: the six older data sets only.",
    "",
    "SOURCES (keep these notices)",
    "Yields: One Acre Fund MEL data (CC BY) and its curated release (Zenodo 11122388, CC BY 4.0); Lacuna Fund / PULA",
    "Zimbabwe (Zenodo 10060610, CC BY 4.0); Vision-guided crop yield data, Zimbabwe 2024 (Zenodo 17626117, CC BY 4.0);",
    "FAO and NASA Harvest Malawi 2022, 2023 (CC BY). Contains modified Copernicus Sentinel data 2015-2024 (Earth",
    "Search, Microsoft Planetary Computer). Copernicus DEM GLO-30; CHIRPS v2.0; SoilGrids 2.0 (ISRIC, CC BY 4.0); ERA5",
    "and AgERA5 (Copernicus Climate Change Service; values modified: monthly sums, cell centres); Sentinel-1 RTC",
    "(Catalyst, Planetary Computer, CC BY 4.0). The AlphaEarth Foundations Satellite Embedding dataset is produced by",
    "Google and Google DeepMind. TESSERA v1.1 (University of Cambridge). Presto, Galileo (NASA Harvest). OlmoEarth",
    "(Ai2): no military or extractive use; these limits pass on to anything made from it; cite Ai2.",
)


ABOUT = {
    "labels": "Every field-season (95,114): survey facts, keep flag and reason. The labels of a locked row are blank.",
    "folds_all": "Fold, locked and gap_1..4 for every label row. It is the lock of a row that is not kept.",
    "funnel_counts": "Label rows per data set, keep flag and exclusion reason; the yield-based reasons are one line.",
    "label_measurements": "The single crop cuts of each field (long); only rows that are not locked.",
}


def lock_sql(schema: str) -> str:
    """The lock of each label row. A kept row: the frozen table ``folds``. Any other row:
    ``folds_all``. A label row with no lock row at all counts as locked: the callers join with
    ``left join`` and test ``locked is distinct from false``."""
    return (f"select a.field_season_id, coalesce(f.locked, a.locked, true) as locked "
            f"from {schema}.folds_all a left join {schema}.folds f using (field_season_id)")


def locked_rows_with_a_label(con: duckdb.DuckDBPyConnection, schema: str = "main") -> int:
    """Locked rows of ``labels`` that still hold a label value or a reason that comes from the yield."""
    held = " or ".join(f"l.{name} is not null" for name in BLANKED)
    reasons = ", ".join(f"'{name}'" for name in LABEL_REASONS)
    found = int(con.execute(f"""
        select count(*) from {schema}.labels l left join ({lock_sql(schema)}) k using (field_season_id)
        where k.locked is distinct from false and ({held} or l.exclusion_reason in ({reasons}))
    """).fetchone()[0])
    cuts = con.execute(
        "select count(*) from duckdb_tables() where database_name = current_database() "
        "and schema_name = ? and table_name = 'label_measurements'", [schema]).fetchone()[0]
    if cuts:                                    # a single crop cut of a locked field is a label too
        found += int(con.execute(f"""
            select count(*) from {schema}.label_measurements m left join ({lock_sql(schema)}) k using (field_season_id)
            where k.locked is distinct from false
        """).fetchone()[0])
    return found


def sha256(path: Path, block: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def make_open_copy(source: Path, target: Path, overwrite: bool = False) -> dict:
    """Write the open copy of ``source`` to ``target`` and return its counts.

    The copy is written to a temporary file first and renamed at the end, so a run that stops
    leaves no half copy under the final name.
    """
    source, target = Path(source), Path(target)
    if not source.exists():
        raise FileNotFoundError(f"the source data file is not there: {source}")
    if target.exists() and not overwrite:
        raise FileExistsError(f"the open copy exists already: {target}")
    partial = target.with_suffix(".partial.duckdb")
    partial.unlink(missing_ok=True)

    con = duckdb.connect(str(partial))
    try:
        con.execute(f"attach '{source.as_posix()}' as src (read_only)")
        tables = [name for (name,) in con.execute(
            "select table_name from duckdb_tables() "
            "where database_name = 'src' and schema_name = 'main' order by table_name").fetchall()]
        for table in tables:
            if table not in ("labels", "readme", "about"):
                con.execute(f'create table "{table}" as select * from src.main."{table}"')
        reasons = ", ".join(f"'{name}'" for name in LABEL_REASONS)
        # Counts of the reasons over all rows. The four reasons that come from the yield are one line here:
        # with them apart, a count minus the open rows of that reason would tell the reason of single
        # locked rows (found by the second review). The paper's funnel by exact reason is in the archive.
        con.execute(f"""
            create table funnel_counts as
            select data_set, keep,
                   case when exclusion_reason in ({reasons}) then '{NEUTRAL_REASON}' else exclusion_reason end
                       as exclusion_reason,
                   count(*) as n_rows
            from src.main.labels group by all order by all
        """)
        blanks = ", ".join(
            f"case when k.locked is distinct from false then null else l.{name} end as {name}" for name in BLANKED)
        con.execute(f"""
            create table labels as
            select l.* replace ({blanks},
                case when k.locked is distinct from false and l.exclusion_reason in ({reasons})
                     then '{NEUTRAL_REASON}' else l.exclusion_reason end as exclusion_reason)
            from src.main.labels l left join ({lock_sql('src.main')}) k using (field_season_id)
        """)
        # the single crop cuts (two boxes of one field): only of rows that are not locked
        raw = [schema for (schema,) in con.execute(
            "select distinct schema_name from duckdb_tables() "
            "where database_name = 'src' and table_name = 'label_measurements' order by 1").fetchall()]
        if raw:
            union = " union all ".join(f'select * from src."{schema}".label_measurements' for schema in raw)
            con.execute(f"""
                create table label_measurements as
                select m.* from ({union}) m join ({lock_sql('src.main')}) k using (field_season_id)
                where k.locked = false
            """)
        con.execute("create table readme (line_no integer, text varchar)")
        con.executemany("insert into readme values (?, ?)", list(enumerate(README)))
        if "about" in tables:
            con.execute("""
                create table about as
                select * from src.main.about
                where object not like 'raw_%' and object not in ('v_kept', 'readme', 'about')
            """)
            for name, what in ABOUT.items():        # the lines that are no longer true for the copy
                con.execute("delete from about where object = ?", [name])
                con.execute(f'insert into about select ?, (select count(*) from "{name}"), ?', [name, what])
        counts = _counts(con, [table for table in tables if table not in ("readme", "about")])
        con.execute(f"""
            create table {INFO_TABLE} as select
                ? as created_utc, ? as source_name, ? as source_bytes, ? as source_sha256,
                ? as blanked_columns, ? as kept_rows, ? as locked_kept_rows, ? as open_kept_rows
        """, [datetime.now(UTC).isoformat(timespec="seconds"), source.name, source.stat().st_size,
              sha256(source), ", ".join(BLANKED), counts["kept_rows"], counts["locked_kept_rows"],
              counts["open_kept_rows"]])
        con.execute("detach src")
    finally:
        con.close()
    target.unlink(missing_ok=True)
    partial.rename(target)
    return counts


def fold_tables_differ(source: Path, target: Path) -> dict[str, int]:
    """Rows of the frozen fold tables that differ between the source file and the open copy.

    It must be 0 for both tables: the folds are read, never made again. The comparison runs in
    SQL on the two fold tables only; they hold no label.
    """
    con = duckdb.connect(str(target), read_only=True)
    try:
        con.execute(f"attach '{Path(source).as_posix()}' as src (read_only)")
        out = {}
        for table in ("folds", "folds_all"):
            one = con.execute(
                f"select count(*) from (select * from src.main.{table} except select * from main.{table})"
            ).fetchone()[0]
            other = con.execute(
                f"select count(*) from (select * from main.{table} except select * from src.main.{table})"
            ).fetchone()[0]
            out[table] = int(one + other)
        return out
    finally:
        con.close()


def _counts(con: duckdb.DuckDBPyConnection, tables: list[str]) -> dict:
    """Counts of the copy, and the two checks that make it an open copy."""
    lost = [table for table in tables if not con.execute(
        f'select (select count(*) from "{table}") = (select count(*) from src.main."{table}")').fetchone()[0]]
    if lost:
        raise RuntimeError(f"a table lost rows in the copy: {lost}")
    locked_with_label = locked_rows_with_a_label(con)
    if locked_with_label:
        raise RuntimeError(f"{locked_with_label} locked rows still hold a label value")
    kept, locked, open_with_yield = con.execute("""
        select count(*), sum(f.locked::int), sum((not f.locked and l.yield_t_ha is not null)::int)
        from folds f join labels l using (field_season_id)
    """).fetchone()
    label_rows, funnel_rows = con.execute(
        "select (select count(*) from labels), (select sum(n_rows) from funnel_counts)").fetchone()
    if label_rows != funnel_rows:
        raise RuntimeError("the funnel counts do not add up to the label rows")
    return {"tables": len(tables), "label_rows": int(label_rows), "kept_rows": int(kept),
            "locked_kept_rows": int(locked), "open_kept_rows": int(kept - locked),
            "open_kept_rows_with_yield": int(open_with_yield), "locked_rows_with_label": int(locked_with_label)}


def main() -> None:
    data = repo_root() / "data"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=data / SOURCE_NAME)
    parser.add_argument("--target", type=Path, default=data / OPEN_COPY_NAME)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    counts = make_open_copy(args.source, args.target, args.overwrite)
    print(json.dumps(counts, indent=2))
    megabytes = args.target.stat().st_size / 1e6
    print(f"wrote {args.target} ({megabytes:,.0f} MB)")


if __name__ == "__main__":
    main()
