"""Check the released pass archive the way a teammate will use it: a copy in an empty folder, opened with
file and network access switched off.

Run: ``python -m cropyield.archive.check``. Exit code 1 when a check fails.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import shapely

from . import catalog, paths, release


def labels_by_country(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Counts only: the check output lands in logs, and an average over all rows would show locked yields."""
    return con.execute("""select f.country_iso3, count(*) fields, count(*) filter (where f.usable_at_field_scale) usable,
                                 count(l.yield_kg_ha) with_yield
                          from fields f join labels l using (fs_key) group by 1 order by 1""").df()


def fields_by_fold(con: duckdb.DuckDBPyConnection, split_name: str) -> pd.DataFrame:
    """Counts only, for the same reason: fold 0 is locked, and so are some fields of the other folds."""
    return con.execute("""select s.fold, count(*) fields, count(l.yield_kg_ha) with_yield
                          from splits s join labels l using (fs_key) where s.split_name = ? group by 1 order by 1""",
                       [split_name]).df()


def picture_problems(con: duckdb.DuckDBPyConnection) -> tuple[list[str], str]:
    """Is every value read with the right offset and scale? For a release with much cloud (DECISIONS, 22 Nov 2026).

    v1 keeps its own rule (99 % of red over all pixels below 1.2); over Rwanda that measures cloud. Here:
      every file read has the offset of the catalogue rule (so one scene with a wrong stored offset is seen);
      clear pixels (SCL 4, 5) of each source and baseline with 1,000 or more of them: 1 % of red in (-0.02, 0.10),
      99 % below 0.6, median NIR in (0.12, 0.45) (a wrong rule or scale for a whole source is seen);
      no scene with 30 or more clear pixels has a median NIR below 0.08 (one broken scene is seen);
      at least 99 % of all pixels above 1.2 are cloud or snow (SCL 8 to 11).
    """
    problems = []
    used = con.execute("""select distinct collection, processing_baseline, boa_offset_applied, dn_add_offset
                          from scene_items where item_id in (select item_id from pass_samples)""").fetchall()
    for collection, baseline, removed, stored in used:
        rule = catalog.dn_add_offset(collection, baseline, removed)
        if stored is None or rule is None or float(stored) != rule:
            problems.append(f"{collection} {baseline}: stored offset {stored}, catalogue rule {rule}")
    read = """with i as (select item_id, any_value(collection) c, any_value(processing_baseline) b,
                                any_value(dn_add_offset) o from scene_items group by 1),
                   r as (select x.item_id, i.c, i.b, i.o, x.scl, (x.b04 + i.o) / 10000.0 red, (x.b08 + i.o) / 10000.0 nir
                         from pass_samples x join i using (item_id)
                         where x.b04 > 0 and i.o is not null and x.read_route = 'direct_cog_all_bands') """
    groups = con.execute(read + """select c, b, o, quantile_cont(red, 0.01), quantile_cont(red, 0.99), median(nir)
                                   from r where scl in (4, 5) group by all having count(*) >= 1000""").fetchall()
    problems += [] if groups else ["no source has 1,000 clear pixels"]
    for c, b, o, low, high, nir in groups:
        if not (-0.02 < low < 0.10 and high < 0.6 and nir is not None and 0.12 < nir < 0.45):
            problems.append(f"{c} {b} offset {o:g}: clear red 1 % {low:.3f}, 99 % {high:.3f}, NIR median {nir}")
    dark = con.execute(read + """select count(*) from (select item_id from r where scl in (4, 5) group by 1
                                                       having count(*) >= 30 and median(nir) < 0.08)""").fetchone()[0]
    if dark:
        problems.append(f"{dark:,} scenes are too dark on clear pixels (median NIR below 0.08)")
    few = con.execute(read + """select coalesce(sum(n), 0) from (select count(*) n from r where scl in (4, 5)
                                                                 group by c, b, o having n < 1000)""").fetchone()[0]
    bright, cloud = con.execute(read + """select count(*), count(*) filter (where scl in (8, 9, 10, 11))
                                          from r where red > 1.2""").fetchone()
    if bright and cloud / bright < 0.99:
        problems.append(f"only {cloud:,} of {bright:,} pixels above 1.2 are cloud or snow")
    shown = "; ".join(problems) or (f"{len(groups)} sources, clear 1 % {min(g[3] for g in groups):.3f} to "
                                    f"{max(g[3] for g in groups):.3f}, 0 dark scenes, {int(few):,} clear pixels in sources "
                                    f"under 1,000; {cloud:,} of {bright:,} above 1.2 are cloud or snow")
    return problems, shown


def unread_parts(con: duckdb.DuckDBPyConnection, inside_deg: float = 0.005) -> int:
    """Passes without data whose place lies well inside (about 500 m) the outline of a readable Level-2A product.

    A tile can be split over two products of one overflight: when one part is not read, its passes show up here.
    """
    outlines = con.execute("""select s.granule_key, s.footprint_wkt from scenes s
                              where s.level = 'L2A' and s.footprint_wkt is not null
                                and s.scene_key in (select scene_key from scene_items where assets_json <> '{}')""").fetchall()
    waiting = con.execute("""select p.granule_key, f.longitude, f.latitude from passes p join fields f using (fs_key)
                             where p.sample_status <> 'sampled_all_bands'""").df()
    points = {key: part for key, part in waiting.groupby("granule_key")}
    found: dict[int, np.ndarray] = {}
    for key, outline in outlines:
        if key not in points:
            continue
        inner = shapely.make_valid(shapely.from_wkt(str(outline))).buffer(-inside_deg)
        hit = shapely.contains_xy(inner, points[key].longitude.to_numpy(float), points[key].latitude.to_numpy(float))
        found[key] = found.get(key, False) | hit
    return int(sum(hit.sum() for hit in found.values()))


def main() -> int:
    source = paths.team_database()
    v1 = paths.release_name() == paths.RELEASE        # the other release has no old labels and no frozen split
    failures: list[str] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        print(("PASS  " if passed else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
        if not passed:
            failures.append(name)

    with tempfile.TemporaryDirectory(prefix="passarchive_check_") as folder:
        copy = Path(folder) / source.name
        shutil.copy2(source, copy)
        check("checksum of the copy equals SHA256SUMS",
              release.sha256(copy) == (source.parent / "SHA256SUMS").read_text(encoding="utf-8").split()[0])
        con = duckdb.connect(str(copy), read_only=True, config={"enable_external_access": "false"})
        one = lambda sql, *args: con.execute(sql, list(args)).fetchone()[0]

        # ---- keys and completeness of the survey side
        check("source_observation_id is unique", one("select count(*) = count(distinct source_observation_id) from source_records"))
        check("every source row has a field-season", one("select count(*) from source_records where field_season_id not in (select field_season_id from fields)") == 0)
        check("field_season_id is unique", one("select count(*) = count(distinct field_season_id) from fields"))
        check("one label row per field-season", one("select (select count(*) from labels) = (select count(*) from fields)"))
        if v1:
            legacy = one("select count(*) from fields where legacy_cohort is not null")
            check("all 11,364 old labels are present", legacy == 11364, f"{legacy}")
        else:
            rows_in, in_scope = one("select count(*) from source_records"), one("select sum(rows_in_scope) from source_files")
            check("every in-scope source row is present", rows_in == in_scope, f"{rows_in:,} of {in_scope:,}")
            low_fs, low_loc = one("select min(fs_key) from fields"), one("select min(loc_key) from locations")
            check("fs_key and loc_key start above the key offset of this release",
                  low_fs > paths.key_offset() and low_loc > paths.key_offset(), f"{low_fs:,}, {low_loc:,}")
            countries = {row[0] for row in con.execute("select distinct country_iso3 from fields where usable_at_field_scale").fetchall()}
            check("the five countries have usable field points", countries == {"TZA", "ZMB", "RWA", "BDI", "UGA"},
                  ", ".join(sorted(countries)))
        check("zero, blank and crop failure are different states",
              one("select count(distinct label_status) from labels") >= (4 if v1 else 3)
              and one("select count(*) from labels where label_status = 'recorded_zero' and yield_kg_ha <> 0") == 0
              and one("select count(*) from labels where label_status in ('not_answered','not_measured') and yield_kg_ha is not null") == 0)
        check("no unusable location has passes", one("select count(*) from passes p join fields f using (fs_key) where not f.usable_at_field_scale") == 0)
        frozen = one("select count(*) from split_specs where frozen")
        same = one("select count(*) from split_specs c where frozen and rows = (select count(*) from splits s where s.split_name = c.split_name)")
        check("every frozen split has all its rows", frozen == same and (frozen > 0 or not v1), f"{same} of {frozen}")

        # ---- time windows and pass counting
        check("24 month cells per dated field-season",
              one("select count(*) from (select fs_key from coverage_months group by 1 having count(*) <> 24)") == 0)
        check("every pass lies in its half-open UTC window",
              one("""select count(*) from passes p join fields f using (fs_key)
                     where not (p.sensing_time_utc >= make_timestamp(cast(case when p.window_kind = 'current' then f.harvest_year else f.harvest_year - 1 end as bigint), 1, 1, 0, 0, 0)
                            and p.sensing_time_utc < make_timestamp(cast(case when p.window_kind = 'current' then f.harvest_year + 1 else f.harvest_year end as bigint), 1, 1, 0, 0, 0))
                        or p.year <> year(p.sensing_time_utc) or p.month <> month(p.sensing_time_utc)""") == 0)
        check("a pass is listed once per field-season and granule",
              one("select count(*) from (select fs_key, granule_key from passes group by all having count(*) > 1)") == 0)
        check("an overflight counts once, whatever the tiles and levels",
              one("select count(*) from (select fs_key, acquisition_id from v_overflights group by all having count(*) > 1)") == 0)
        check("month counts equal the passes table",
              one("select (select sum(n_passes) from coverage_months) = (select count(*) from passes)"))
        check("master holds every pass and every field-season, once",
              one("select count(*) from master") == one("select count(*) from passes")
              + one("select count(*) from fields where fs_key not in (select fs_key from passes)")
              and one("select count(distinct field_season_id) from master") == one("select count(*) from fields"))
        rows, in_lists = con.execute("select count(*), sum(n_passes) from field_xy").fetchone()
        check("field_xy has one row per field-season and holds every pass in its lists",
              rows == one("select count(*) from fields") and in_lists == one("select count(*) from passes"),
              f"{rows:,} rows, {in_lists:,} passes")
        check("no catalogue request failed", one("select count(*) from catalog_queries where status <> 'ok'") == 0)

        # ---- values
        check("a measurement is stored once per location and scene",
              one("select count(*) from (select loc_key, scene_key from pass_samples group by all having count(*) > 1)") == 0)
        low, high = con.execute("""select quantile_cont(b04, 0.01), quantile_cont(b04, 0.99) from v_reflectance
                                   where b04 is not null""").fetchone()
        if v1:
            check("red reflectance is in a physical range (offset applied once)",
                  low is not None and -0.05 < low < 0.3 and 0.02 < high < 1.2, f"1 % {low:.3f}, 99 % {high:.3f}")
        else:
            problems, shown = picture_problems(con)
            check("red reflectance is in a physical range (offset applied once, by source and scene on clear pixels)",
                  low is not None and -0.05 < low < 0.3 and high > 0.02 and not problems,
                  f"all pixels 1 % {low:.3f}, 99 % {high:.3f}; {shown}")
            waiting = one("select count(*) from passes where sample_status = 'not_sampled_yet'")
            check("every pass with a public file was read", waiting == 0, f"{waiting:,} not read")
            missed = unread_parts(con)
            allowed = 0.001 * one("select count(*) from passes where sample_status = 'sampled_all_bands'")
            check("no part of a split tile is left unread (at most 0.1 % at outline edges)", missed <= allowed,
                  f"{missed:,} passes without data inside a product outline")

        # ---- the four uses
        field = con.execute("""select fs_key, any_value(year), any_value(month) from pass_bands_wide
                               where read_route = 'direct_cog_all_bands' group by fs_key, year, month
                               order by count(*) desc, fs_key limit 1""").fetchone()
        if field is None:
            check("a field with all-band samples exists", False)
        else:
            fs_key, year, month = field
            listed = con.execute("select count(*), count(distinct acquisition_id) from passes where fs_key = ? and year = ? and month = ?",
                                 [fs_key, year, month]).fetchone()
            bands = con.execute("select * from pass_bands_wide where fs_key = ? and year = ? and month = ? order by sensing_time_utc",
                                [fs_key, year, month]).df()
            print(f"\n(a) field-season fs_key {fs_key}, {year}-{month:02d}: {listed[0]} passes of {listed[1]} overflights listed, "
                  f"{len(bands)} with band values")
            print(bands[["sensing_time_utc", "mgrs_tile", "scene_cloud_cover_percent", "sample_status", "b02", "b04", "b08", "b11", "scl"]]
                  .to_string(index=False))
            check("(a) every acquisition of one field in one month, with bands", listed[0] > 0 and len(bands) > 0)
            months = con.execute("select window_kind, year, month, n_passes, n_overflights, n_outside_swath_per_catalogue, n_sampled_all_bands, n_not_sampled, month_status "
                                 "from coverage_months where fs_key = ? order by year, month", [fs_key]).df()
            print("\n(b) all 24 months of that field-season\n" + months.to_string(index=False))
            check("(b) 24 months, empty months included", len(months) == 24)
            rules = con.execute("""
                select year, month, a.ndvi_median_scl_vegetation_or_bare, b.gcvi_max_cloud_probability_below_20
                from (select year, month, median(ndvi) ndvi_median_scl_vegetation_or_bare from v_ndvi_v1
                      where fs_key = ? and scl in (4, 5) group by all) a
                full join (select year, month, max(gcvi) gcvi_max_cloud_probability_below_20 from v_gcvi_v1
                           where fs_key = ? and (cld < 20 or (cld is null and scl in (4, 5, 6))) group by all) b
                using (year, month) order by 1, 2""", [fs_key, fs_key]).df()
            print("\n(c) two monthly rules from the same passes\n" + rules.to_string(index=False))
            check("(c) two different monthly rules from the same passes", len(rules) > 0)
        if v1:
            name = "frozen/v2/zimbabwe_lacuna_2022_2023/s1_cc2km"
            joined = fields_by_fold(con, name)
            print(f"\n(d) split {name} joined to labels\n" + joined.to_string(index=False))
            check("(d) a named split joined to labels", len(joined) == 5 and int(joined.fields.sum()) == 1880)
        else:
            joined = labels_by_country(con)
            print("\n(d) labels by country\n" + joined.to_string(index=False))
            check("(d) labels joined to fields by key", int(joined.fields.sum()) == one("select count(*) from fields"))
        con.close()

        # ---- a new split in a scratch copy leaves the frozen ones as they are
        scratch = Path(folder) / "scratch.duckdb"
        shutil.copy2(copy, scratch)
        con = duckdb.connect(str(scratch), read_only=True)
        before = con.execute("select md5(string_agg(split_name || field_season_id || fold, ',' order by split_name, field_season_id)) "
                             "from splits").fetchone()[0]
        mine = con.execute("select field_season_id, fs_key % 3 as fold from fields where "
                           + ("legacy_cohort = 'malawi_2023'" if v1 else "country_iso3 = 'UGA'")).df()
        con.close()
        csv = Path(folder) / "my_split.csv"
        mine.to_csv(csv, index=False)
        added = release.register_split(scratch, "team/example/v1", csv)
        con = duckdb.connect(str(scratch), read_only=True)
        after = con.execute("select md5(string_agg(split_name || field_season_id || fold, ',' order by split_name, field_season_id)) "
                            "from splits where split_name like 'frozen/%'").fetchone()[0]
        con.close()
        check("a new split is added and the frozen memberships do not change", added == len(mine) and before == after,
              f"{added} rows added")
        try:
            release.register_split(scratch, "team/example/v1", csv)
            check("a split name cannot be used twice", False)
        except SystemExit:
            check("a split name cannot be used twice", True)
    print(f"\n{len(failures)} failed" if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 60)
    sys.exit(main())
