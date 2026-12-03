"""03  Make a cleaning table of the build from the team's curated table: the pictures only, no yield.

Reads  the curated table (e.g. data/clean/full_year.parquet, written by 01_clean_dataset.py): only the
       column field_season_id, the flag in_combination_cohort and the band columns {band}_m{month};
       never the yield. It also reads the ids of the table folds of the open copy
       data/team_data_open_v1.duckdb (made by 02_open_copy.py).
Writes data/clean/team_<source name>_pictures.parquet (or --out): id and band columns of the kept rows,
       sorted by id; its file metadata says what its months are and which file it was made from.
Run from the repository folder (C:/Dev/DSC291DSSD):
    python scripts/0_data/03_pictures_table.py data/clean/full_year.parquet --months calendar
           [--out data/clean/team_full_year_pictures.parquet] [--force]        (a few seconds)

Copied from old/archive/clean_build_28nov/scripts/make_cleaning_table.py (main) and the function
write_pictures_table of old/archive/clean_build_28nov/src/cropyield/data/curated.py, with what it
needs from that old package copied in: kept_ids and pictures_table (data/curated.py), connect and
repo_root (data/loader.py), lock_sql and locked_rows_with_a_label (data/open_copy.py), sha256_file
(provenance.py), LockError (protocol.py), and the constants of features/monthly.py.

``--months calendar``: month 1 of a band column is January of the season year (the team's full-year
table). ``--months season``: month 1 is the first month of the season calendar, as in the data file.
There is no default: the two give other inputs, and a wrong word would go unseen.

What stays behind, on purpose:

- the yield. The curated table holds the yield of each row, the locked rows too. It is never read
  here: the column is not among the columns that are asked for;
- positions, dates and flags;
- the rows that the build does not keep. They have no fold in the frozen fold table, and many have a
  position that is not usable, so they can be neither test rows nor training rows;
- the other predictors (weather, soil, terrain, changes against the year before).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

# --- from old/archive/clean_build_28nov/src/cropyield/features/monthly.py
BAND_COLUMN = re.compile(r"^(b\d\d|b8a)_m([1-9]|1[0-2])$")       # a band of one month in a cleaning table
NEEDED_FOR_INDICES = ("b03", "b04", "b05", "b06", "b08", "b8a", "b11")
SEASON_MONTHS = 9                                # a season calendar has nine months
MONTH_KINDS = ("season", "calendar")
MONTHS_KEY = "cropyield.months_are"              # in the file metadata of a Parquet cleaning table

# --- from old/archive/clean_build_28nov/src/cropyield/data/curated.py
COHORT = "in_combination_cohort"         # the flag of the curated table: the rows that the build keeps
SOURCE_KEY, SOURCE_HASH_KEY = "cropyield.made_from", "cropyield.made_from_sha256"
NEVER_READ = ("yield_t_ha",)

# --- from old/archive/clean_build_28nov/src/cropyield/data/loader.py
OPEN_COPY_NAME = "team_data_open_v1.duckdb"
ENV_VAR = "CROPYIELD_DATA"

# --- from old/archive/clean_build_28nov/src/cropyield/data/open_copy.py
BLANKED = ("yield_raw", "yield_t_ha", "zero_evidence", "label_status")   # label values of a row
LABEL_REASONS = ("zimbabwe_2024_zero", "no_yield", "yield_formula_mismatch", "yield_above_15_t_ha")
INFO_TABLE = "open_copy_info"


# --- from old/archive/clean_build_28nov/src/cropyield/protocol.py
class LockError(RuntimeError):
    """A locked row, or a table without its lock columns, came near a model or a score."""


# --- from old/archive/clean_build_28nov/src/cropyield/provenance.py
_seen: dict[tuple, str] = {}


def sha256_file(path: Path) -> str:
    """The SHA-256 of a file. A second call for the same file (same size and time) is free."""
    path = Path(path)
    state = path.stat()
    key = (str(path.resolve()), state.st_size, state.st_mtime_ns)
    if key not in _seen:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        _seen[key] = digest.hexdigest()
    return _seen[key]


# --- from old/archive/clean_build_28nov/src/cropyield/data/open_copy.py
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


# --- from old/archive/clean_build_28nov/src/cropyield/data/loader.py
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_path() -> Path:
    """The open copy: the path in the environment variable CROPYIELD_DATA, else data/ of the repo."""
    return Path(os.environ.get(ENV_VAR, repo_root() / "data" / OPEN_COPY_NAME))


def connect(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """A read-only connection to the open copy. Any other file is refused."""
    path = Path(path) if path is not None else default_path()
    if not path.exists():
        raise FileNotFoundError(
            f"the open copy is not there: {path}. Make it with scripts/0_data/02_open_copy.py")
    con = duckdb.connect(str(path), read_only=True)
    is_open_copy = con.execute(
        "select count(*) from information_schema.tables where table_name = ?", [INFO_TABLE]
    ).fetchone()[0]
    if not is_open_copy:
        con.close()
        raise LockError(f"{path.name} is not an open copy: it can hold locked yields")
    held = locked_rows_with_a_label(con)        # the name of a table proves nothing: count the values
    if held:
        con.close()
        raise LockError(f"{path.name} says it is an open copy, but {held} locked rows hold a label")
    return con


# --- from old/archive/clean_build_28nov/src/cropyield/data/curated.py
def kept_ids(path: Path | None = None) -> set[str]:
    """The field-seasons of the frozen fold table (open and locked): the rows of the build."""
    con = connect(path)
    try:
        return set(con.execute("select field_season_id from folds").df()["field_season_id"])
    finally:
        con.close()


def pictures_table(source: Path, months: str, kept: set[str] | None = None):
    """The cleaning table (a pyarrow table) that the pictures of ``source`` make.

    ``months`` says what a month number of the band columns means: ``calendar`` or ``season``.
    ``kept`` = the ids of the build's rows. When the source has the flag ``in_combination_cohort``,
    only the rows with that flag stay. With ``kept`` given, each row that stays must be a kept row,
    and a table with calendar months must hold each kept row (the data file cannot fill in a
    calendar month).
    """
    if months not in MONTH_KINDS:
        raise ValueError(f"months must be one of {MONTH_KINDS}, not {months!r}")
    source = Path(source)
    names = pq.ParquetFile(source).schema_arrow.names
    if "field_season_id" not in names:
        raise ValueError("the curated table has no column field_season_id")
    bands = [name for name in names if BAND_COLUMN.match(name)]
    if not bands:
        raise ValueError("the curated table has no band column ({band}_m{month})")
    have = {BAND_COLUMN.match(name).group(1) for name in bands}
    lacking = [band for band in NEEDED_FOR_INDICES if band not in have]
    if lacking:
        raise ValueError(f"the curated table lacks the bands {lacking}, which the indices need")
    last = max(int(BAND_COLUMN.match(name).group(2)) for name in bands)
    if months == "season" and last > SEASON_MONTHS:
        raise ValueError(f"the table has band columns of month {last}: these cannot be season months (1 to "
                         f"{SEASON_MONTHS})")
    wanted = ["field_season_id", *([COHORT] if COHORT in names else []), *bands]
    if set(NEVER_READ) & set(wanted):                        # the yield is never among the columns read
        raise RuntimeError(f"a column that must never be read is among the columns asked for: {NEVER_READ}")
    table = pq.read_table(source, columns=wanted)
    if COHORT in names:
        table = table.filter(table[COHORT]).select(["field_season_id", *bands])
    ids = table["field_season_id"].to_pylist()
    if len(set(ids)) != len(ids):
        raise ValueError("the curated table lists a field more than once")
    if kept is not None:
        unknown = set(ids) - kept
        if unknown:
            raise ValueError(f"{len(unknown):,} rows of the curated table are no kept field-season of the build")
        missing = kept - set(ids)
        if missing and months == "calendar":
            raise ValueError(f"the curated table lacks {len(missing):,} kept field-seasons. A table with calendar "
                             "months must hold each of them: the data file has season months and cannot fill in")
    table = table.sort_by("field_season_id")
    return table.replace_schema_metadata({
        MONTHS_KEY: months, SOURCE_KEY: source.name, SOURCE_HASH_KEY: sha256_file(source)})


def write_pictures_table(source: Path, target: Path, months: str, data_file: Path | None = None,
                         force: bool = False) -> dict:
    """Write the cleaning table of ``source`` to ``target`` and say what it holds."""
    source, target = Path(source), Path(target)
    if target.exists() and not force:
        raise FileExistsError(f"{target} is there already (pass force to write it again)")
    table = pictures_table(source, months, kept_ids(data_file))
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)
    bands = [name for name in table.schema.names if name != "field_season_id"]
    frame = table.select(bands).to_pandas()
    return {"source": source.name, "source_sha256": sha256_file(source), "target": str(target),
            "target_sha256": sha256_file(target), "months_are": months, "rows": table.num_rows,
            "band_columns": len(bands),
            "bands": len({BAND_COLUMN.match(name).group(1) for name in bands}),
            "months": len({BAND_COLUMN.match(name).group(2) for name in bands}),
            "rows_without_a_picture": int(frame.isna().all(axis=1).sum()),
            "columns": table.schema.names[:1] + ["... the band columns only"]}


# --- from old/archive/clean_build_28nov/scripts/make_cleaning_table.py
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="the curated table (Parquet)")
    parser.add_argument("--months", required=True, choices=MONTH_KINDS,
                        help="what a month number of its band columns means")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="write the target again when it is there")
    args = parser.parse_args()
    target = args.out or repo_root() / "data" / "clean" / f"team_{args.source.stem}_pictures.parquet"
    made = write_pictures_table(args.source, target, args.months, force=args.force)
    width = max(len(name) for name in made)
    for name, value in made.items():
        print(f"{name:<{width}}  {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
