"""04  Reconstruct Zida's assignment from locations and check every ID against the frozen map."""
import argparse

from cropyield import spatial_cluster_folds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the frozen map (the default)")
    parser.parse_args()
    spatial_cluster_folds.main()
