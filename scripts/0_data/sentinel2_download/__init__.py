"""The shared crop-yield and Sentinel-2 pass archive (release ``passarchive_v1``).

It records what the surveys reported and what the satellite observed, with no cloud mask, no monthly rule
and no split applied. Four steps, run in this order (each is a module):

    python -m cropyield.archive.survey      every survey row, field-seasons, labels, frozen splits
    python -m cropyield.archive.catalog     every Sentinel-2 product over every usable location
    python -m cropyield.archive.sampling    native-pixel band values from the public files (resumable)
    python -m cropyield.archive.release build    the portable DuckDB file with README and dictionary
"""
from pathlib import Path

# Repository root: three levels above this file (copied from cropyield/__init__.py, where it was parents[2]).
ROOT = Path(__file__).resolve().parents[3]

RELEASE = "passarchive_v1"
# The five One Acre Fund countries that v1 lacks (Tanzania, Zambia, Rwanda, Burundi, Uganda), built the same way into
# their own database. Choose it with the environment variable PASSARCHIVE_RELEASE=passarchive_oaf5_v1.
OAF5 = "passarchive_oaf5_v1"
# Integer keys (fs_key, loc_key) of each release start above this number, so that two releases can be joined.
KEY_OFFSET = {RELEASE: 0, OAF5: 1_000_000}
