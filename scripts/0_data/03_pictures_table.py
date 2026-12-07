"""03  Build development fields' calendar-month pictures directly from the team's full database.

Month 1 is January of the harvest year. The same native-grid, clear-pixel rule as
the team's curation is applied to the requested locations. Only the field ID and
120 reflectances are written to this reproducible cache. No crop-cut values are read.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cropyield import data
from curation_optics import BANDS, monthly_optics


def build():
    source_hash = data.verify_database()
    meta = data.field_metadata()
    keys = meta.loc[meta.fold.between(1, 4), ["field_season_id", "season_year"]]
    keys = keys.rename(columns={"season_year": "harvest_year"})
    monthly = monthly_optics(Path(data.DATA_FILE), keys)
    if monthly.duplicated(["field_season_id", "month"]).any() or not monthly.month.between(1, 12).all():
        raise ValueError("Unexpected month or duplicate development field-month")
    wide = monthly.pivot(index="field_season_id", columns="month", values=list(BANDS))
    wide = wide.reindex(index=keys.field_season_id, columns=pd.MultiIndex.from_product([BANDS, range(1, 13)]))
    wide.columns = [f"{band}_m{month}" for band, month in wide.columns]
    table = pa.Table.from_pandas(wide.reset_index(), preserve_index=False)
    table = table.replace_schema_metadata({b"database_sha256": source_hash.encode(),
                                          b"fold_sha256": data.FOLD_SHA256.encode(),
                                          b"months": b"calendar"})
    destination = data.PICTURES_FILE
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        pending = Path(scratch) / destination.name
        pq.write_table(table, pending)
        pending.replace(destination)
    print(f"{len(wide):,} development fields, {len(wide.columns)} band-months: {destination}")


if __name__ == "__main__":
    build()
