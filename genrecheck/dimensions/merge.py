"""Join the measures of the five dimensions into one table, one row per target.

  python -m genrecheck.dimensions.merge --distribution results/dimensions/distribution.csv \
      --context results/dimensions/context.csv --numbers results/dimensions/numbers.csv --out results/tables/dimensions.csv.gz
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("distribution", "context", "numbers", "out"):
        ap.add_argument("--" + name, required=True)
    args = ap.parse_args()
    table = pd.read_csv(args.distribution)
    for path, cols in ((args.context, ["id", "context_target", "context_source"]), (args.numbers, ["id", "numbers"])):
        table = table.merge(pd.read_csv(path, keep_default_na=False, na_values=[""])[cols], on="id", how="left")
    table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
