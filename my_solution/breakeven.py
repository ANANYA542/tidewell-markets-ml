"""Gate 1 (is the move big enough?) and a first look at gate 2 (can we see it coming?).

    .venv/bin/python my_solution/breakeven.py --data data/parquet --start 2023-09-04 --end 2023-09-08

Descriptive only: cut-offs are picked on the same days they are measured on, so the
"net" numbers are optimistic. They tell us where to look, not what we would earn.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_day  # noqa: E402

from tidewell.config import load_config  # noqa: E402
from tidewell.data.loader import iter_days  # noqa: E402

def rank_corr(x, y):
    ok = y.notna()
    return x[ok].rank().corr(y[ok].rank())


H = (1, 5, 10, 30, 60, 300, 900)
Z99 = 2.576                     # only 1% of forecasts are stronger than this many std devs


def main():
    p = argparse.ArgumentParser()
    for name in ("--data", "--start", "--end"):
        p.add_argument(name, required=True)
    a = p.parse_args()
    fee = load_config()["costs"]["taker_fee_bp"]

    days = []
    for d in iter_days(a.data, a.start, a.end):
        f = build_day(d, H)
        f["day"] = str(d.day)
        days.append(f)
        print(f"  {d.day}: {len(f):,} rows", flush=True)
    df = pd.concat(days, ignore_index=True)
    cost = 2 * fee + df.spread_bp.mean()          # two fees + half the spread on each side
    print(f"\nRound trip: fees {2 * fee:.2f} bp + spread {df.spread_bp.mean():.3f} bp = {cost:.2f} bp "
          f"(before size and compute)")

    print("\n1) IS THE MOVE BIG ENOUGH?")
    print(f"{'hold':>6} {'avg |move|':>11} {'std':>7} {'% above cost':>13} {'skill needed':>13}")
    for h in H:
        r = df[f"label_ret_{h}s"].dropna()
        print(f"{h:>5}s {r.abs().mean():>9.2f}bp {r.std():>7.2f} {100 * (r.abs() > cost).mean():>12.1f}% "
              f"{cost / (Z99 * r.std()):>13.3f}")

    feats = [c for c in df if not c.startswith("label_") and c not in ("ts", "day", "spread_bp")
             and not c.startswith("vol_")]
    n_days = df.day.nunique()
    print("\n2) SKILL OF EACH FEATURE ON ITS OWN (average of the daily rank correlations;")
    print(f"   in brackets: days out of {n_days} with the same sign as the average)")
    print(f"{'':>9}" + "".join(f"{str(h) + 's':>13}" for h in H))
    for c in feats:
        line = f"{c:>9}"
        for h in H:
            ic = np.array([rank_corr(g[c], g[f"label_ret_{h}s"]) for _, g in df.groupby("day")])
            line += f"{ic.mean():>+9.3f} ({int((np.sign(ic) == np.sign(ic.mean())).sum())})"
        print(line)

    print("\n3) STRONGEST 1% OF EACH FEATURE: average move in the predicted direction, bp, BEFORE costs")
    print(f"   (compare with the {cost:.2f} bp round trip)")
    print(f"{'':>9}" + "".join(f"{str(h) + 's':>9}" for h in H))
    for c in feats:
        strong = df[df[c].abs() >= df[c].abs().quantile(0.99)]
        line = f"{c:>9}"
        for h in H:
            g = (np.sign(strong[c]) * strong[f"label_ret_{h}s"]).mean()
            line += f"{g:>+9.2f}"
        print(line)
    print("   A minus sign means the feature points the wrong way (price tends to reverse).")


if __name__ == "__main__":
    main()
