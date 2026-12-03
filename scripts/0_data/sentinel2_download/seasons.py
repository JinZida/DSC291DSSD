"""Fixed season windows: whole calendar months per country and season, from crop calendars, never from label dates.

A window ends in the harvest year. ``(first_month, n_months)``: Kenya ``(2, 8)`` is February to September of the
harvest year; Malawi ``(10, 9)`` is October of the year before to June. Decided 2026-10-25 (Kenya, Malawi,
Zimbabwe) and 2026-11-21 (the five new One Acre Fund countries, `docs/DECISIONS.md`). Rule for the new ones: from
about one month before the main sowing month to the end of the main harvest month (FAO GIEWS country briefs), at
most 9 months.

The pass archive holds the harvest year and the year before (calendar years), so months of the "one year earlier"
season that fall two calendar years before the harvest are not in the database.
"""
from __future__ import annotations

import pandas as pd

MAIN = "main"
WINDOWS: dict[tuple[str, str], tuple[int, int]] = {
    ("KEN", MAIN): (2, 8),     # long rains: February to September
    ("MWI", MAIN): (10, 9),    # October (year before) to June
    ("ZWE", MAIN): (10, 9),
    ("TZA", MAIN): (10, 9),    # southern highlands, msimu: sowing Nov-Dec, harvest to June
    ("TZA", "masika"): (1, 8), # north-east (Arusha), long rains: sowing mid-Feb to Apr, harvest Jul-Aug -> Jan to Aug
    ("ZMB", MAIN): (10, 9),    # sowing Nov-Dec, harvest Apr-Jun
    ("UGA", MAIN): (2, 8),     # first season: sowing Feb-Apr, harvest Jun-Aug (as Kenya)
    ("RWA", "A"): (8, 7),      # season A: sowing Sep-Oct, harvest Dec-Feb -> August (year before) to February
    ("RWA", "B"): (1, 7),      # season B: sowing Feb-Mar, harvest Jun-Jul -> January to July
    ("BDI", "A"): (8, 7),
    ("BDI", "B"): (1, 7),
    ("NGA", MAIN): (4, 8),     # northern Nigeria main season: April to November (no usable location in the data)
}
SEASON_OF_RAW = {"a": "A", "a season": "A", "first season": "A", "b": "B", "b season": "B", "second season": "B"}
TWO_SEASONS = {"RWA", "BDI"}
TZA_NORTH_OF = -6.0    # the One Acre Fund fields of Tanzania north of 6 degrees south are in Arusha (bimodal north-east)


def season_key(country: str, season_raw, latitude=None) -> str:
    """``A`` or ``B`` for Rwanda and Burundi (from the provider's season column); ``masika`` for a Tanzanian field
    north of 6 degrees south (by its place, not by any date); ``main`` elsewhere."""
    if country == "TZA" and latitude is not None and not pd.isna(latitude) and latitude > TZA_NORTH_OF:
        return "masika"
    if country not in TWO_SEASONS:
        return MAIN
    text = "" if season_raw is None or pd.isna(season_raw) else str(season_raw).strip().lower()
    if text not in SEASON_OF_RAW:
        raise ValueError(f"{country}: unknown season {season_raw!r}")
    return SEASON_OF_RAW[text]


def window(country: str, season: str = MAIN) -> tuple[int, int]:
    return WINDOWS[(country, season)]


def spans_new_year(first: int, n_months: int) -> bool:
    return first + n_months - 1 > 12


def place(country: str, season: str, harvest_year: int, year: int, month: int) -> tuple[str | None, int | None]:
    """Where the calendar month ``year-month`` falls for a field-season: (``this_season`` / ``previous_year`` / None,
    season month 1..n). The previous year is the same season one year earlier."""
    first, n = window(country, season)
    season_month = (month - first) % 12 + 1
    if season_month > n:
        return None, None
    season_year = year + (1 if spans_new_year(first, n) and month >= first else 0)
    which = {harvest_year: "this_season", harvest_year - 1: "previous_year"}.get(season_year)
    return (which, season_month) if which else (None, None)


def months_mask(country: str, season: str, kind: str) -> int:
    """12-bit mask (bit 0 = January) of the months of this season in the calendar year ``current`` (harvest year) or
    ``previous`` (the year before); used to read the growing season first."""
    first, n = window(country, season)
    mask = 0
    for step in range(n):
        month = (first - 1 + step) % 12 + 1
        in_year_before = spans_new_year(first, n) and month >= first
        if (kind == "previous") == in_year_before:
            mask |= 1 << (month - 1)
    return mask


def not_in_database(country: str, season: str) -> list[int]:
    """Season months of the earlier season that fall two calendar years before the harvest (not in the archive)."""
    first, n = window(country, season)
    return list(range(1, 13 - first + 1)) if spans_new_year(first, n) else []
