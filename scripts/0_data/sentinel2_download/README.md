# Sentinel-2 download code (pass archive)

This is the code that fetched the Sentinel-2 data of the study. It is a verbatim copy of
`src/cropyield/archive/` of the old project (`DSC-291-Final-Project`). Only the import lines changed
(`from cropyield.archive import ...` became `from . import ...`), `ROOT` is now defined in `__init__.py`,
and the worker command in `sampling.py` names `sentinel2_download.sampling`. The docstrings still say
`python -m cropyield.archive.<module>`; read that as `python -m sentinel2_download.<module>`, run from `scripts/0_data`.

**This code is kept for reference. It was not re-run in the clean repository.** It downloads many hours of data.

## Files

- `__init__.py` - release names (`passarchive_v1`, `passarchive_oaf5_v1`), key offsets, repository `ROOT`.
- `paths.py` - every folder the build reads or writes (`data/raw`, `data/<release>/staging`, `data/<release>/release`).
- `ids.py` - key functions: field-season, location, overflight, granule and scene ids.
- `seasons.py` - fixed season windows (calendar months) per country.
- `survey.py` - step 1: reads every survey row, makes field-seasons, labels, locations, old splits (v1).
- `survey_oaf5.py` - step 1 for release `passarchive_oaf5_v1`; `survey.build()` calls it when that release is chosen.
- `catalog.py` - step 2: lists every Sentinel-2 product over every location (catalogue search only, no pixels).
- `sampling.py` - step 3: reads the native pixel of every band for every pass from public COG files.
- `download_all.py` - repeats step 3 until every unit is read; can then run step 4 and the checks.
- `release.py` - step 4: puts the staged Parquet tables into one DuckDB file with README, dictionary, manifest.
- `check.py` - opens a copy of the released file without file or network access and checks it.

## Run order (from `__init__.py` and the `__main__` blocks)

1. `python -m sentinel2_download.survey`
2. `python -m sentinel2_download.catalog` (then `python -m sentinel2_download.catalog --planetary` adds Planetary Computer items for granules with no other file)
3. `python -m sentinel2_download.sampling --minutes 30 --processes 6` (or `--plan` first), or
   `python -m sentinel2_download.download_all --processes 6 --threads 32 --then-build`
4. `python -m sentinel2_download.release build`
5. `python -m sentinel2_download.check`

For the second release, set `PASSARCHIVE_RELEASE=passarchive_oaf5_v1` and run the same steps.

## Catalogues and endpoints it reads

- Earth Search STAC: `https://earth-search.aws.element84.com/v1/search`, collections `sentinel-2-c1-l2a` and `sentinel-2-l2a`.
- Copernicus Data Space OData: `https://catalogue.dataspace.copernicus.eu/odata/v1/Products` (product list only).
- Planetary Computer STAC: `https://planetarycomputer.microsoft.com/api/stac/v1/search` (`sentinel-2-l2a`), and its
  free token service `https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a` for reading files.
- Pixels: the asset `href` of each item (COG files), read with `rasterio` through `/vsicurl/`.

## Inputs that are NOT in this repository

- `data/raw/one_acre_fund_full/one_acre_fund_mel_data_all_countries.xlsx`
- `data/raw/one_acre_fund_curated/One_Acre_Fund_MEL_maize_survey_data_2016-2022.csv`
- `data/raw/zimbabwe/Lacuna_Yield_data_geojson-2023.geojson`
- `data/raw/vision_guided_yield_estimation/metadata.csv`
- `data/raw/malawi/mwi_mwi_lc_fo_202205_averageyield_v1.zip`, `data/raw/malawi/mwi_kas_lc_fo_202305_cc_yield.zip`
- `data/v2/processed/labels_v2.parquet`, `data/splits/*.csv`, `data/v2/splits/*.csv` (v1 survey step only)
- `data/v2/cropyield.duckdb` (v1 release step only; see below)

## What it writes

- `data/<release>/staging/survey|catalog|samples/` - Parquet tables, saved catalogue pages, one Parquet file per image block.
- `data/<release>/release/<release>.duckdb` with `README.md`, dictionary, `manifest.json` and checksum.

## Relation to `data/team_data_full_v1.duckdb`

- Schema `raw_v1` = the file `passarchive_v1.duckdb` (Kenya, Malawi, Zimbabwe). Schema `raw_oaf5` = the file
  `passarchive_oaf5_v1.duckdb` (Tanzania, Zambia, Rwanda, Burundi, Uganda).
- Both schemas hold exactly the tables that `release.py` creates (`fields`, `locations`, `labels`, `scenes`,
  `scene_items`, `granules`, `passes`, `pass_samples`, `pixel_samples`, `catalog_queries`, `build_info`, ...) and its views
  (`master`, `pass_bands_wide`, `v_reflectance`, ...). The view `split_membership_full` was left out.
- The copy into the team file was made by `scripts/share/build_team_full.py` of the old project (`copy_archive`). That
  script is not in this repository.
- `build_info.release` is `passarchive_v1` in `raw_v1` and `passarchive_oaf5_v1` in `raw_oaf5`.

## Was `raw_oaf5` fetched by the same code?

Yes. `raw_oaf5` was built by this same package with `PASSARCHIVE_RELEASE=passarchive_oaf5_v1`: `survey.py` hands
step 1 to `survey_oaf5.py`; steps 2 to 4 are the same modules. `raw_oaf5.build_info.details_json` stores the SHA-256
of all 11 `.py` files; all 11 match the old files `src/cropyield/archive/*.py` byte for byte. In this copy only
`ids.py` and `seasons.py` still match (the others have the changed import lines).

`raw_v1.build_info` has no code hashes (built 19 Nov 2026, before that field was added), so the code that built
`raw_v1` cannot be proven identical to this copy. The `git_commit` in both `build_info` rows (`aea4350`) does not hold
this code: `src/cropyield/archive/` was never committed in the old repository.

## Other download code

783 rows of `raw_v1.pass_samples` have `read_route = 'reused_v2_chip_10m_bands'`. `release.py` copied these four
10 m bands from the old database `data/v2/cropyield.duckdb`. Those chips were downloaded by
`scripts/step5_download_imagery.py` (Earth Search COGs) and loaded by `scripts/step6_build_database.py` of the old
project. They are not copied here. All other `pass_samples` rows (`direct_cog_all_bands`) come from `sampling.py`.
