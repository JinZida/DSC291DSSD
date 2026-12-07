"""Check the fold membership of paired RQ3/RQ4 predictions before reading their outcomes."""
import pandas as pd
import pyarrow.parquet as pq

from cropyield import data, splits


def read_predictions(path, *, columns=None, filters=None):
    """Require the complete scored development cohort, even when only some rows are requested."""
    meta = data.field_metadata()
    expected = meta.field_season_id[meta.fold.isin(splits.OPEN_FOLDS) & meta.data_set.isin(data.SCORED)]
    actual = pq.read_table(path, columns=["field_season_id"], use_pandas_metadata=False)[0].unique()
    if set(actual.to_pylist()) != set(expected):
        raise ValueError(f"{path} does not contain exactly the scored development fields from folds 1–4")
    return pd.read_parquet(path, columns=columns, filters=filters)
