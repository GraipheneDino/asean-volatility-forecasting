"""Download and clean every market from the command line.

    python -m asean_risk.download                 # all markets
    python -m asean_risk.download jkse sti        # just these
    python -m asean_risk.download --refresh       # ignore the cache, download again
    python -m asean_risk.download --start 2010-01-01
"""

import argparse

from .data import DEFAULT_START, DataUnavailable, load_market
from .markets import MARKETS


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean ASEAN index data.")
    parser.add_argument("markets", nargs="*", default=list(MARKETS), help=f"any of: {', '.join(MARKETS)}")
    parser.add_argument("--start", default=DEFAULT_START, help=f"first date, default {DEFAULT_START}")
    parser.add_argument("--refresh", action="store_true", help="download again even if cached")
    args = parser.parse_args()

    loaded, skipped = [], []
    for key in args.markets:
        print("-" * 60)
        try:
            load_market(key, start=args.start, refresh=args.refresh, verbose=True)
            loaded.append(key)
        except DataUnavailable as err:
            print(f"{key}: skipped. {err}")
            skipped.append(key)

    print("=" * 60)
    print(f"loaded:  {', '.join(loaded) or 'none'}  (clean files in data/processed/)")
    if skipped:
        print(f"skipped: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
