"""Do the rules that looked best in September still work in weeks they have never seen?

    .venv/bin/python my_solution/fresh_weeks.py --data data/parquet \
        --calib 2023-09-04:2023-09-08 \
        --fresh 2023-06-05:2023-06-09 2023-11-06:2023-11-10 2024-01-08:2024-01-12

The cut-off for a "big move" is chosen on the calib week only and then frozen.
Pretend trades of 1 ETH, one at a time: buy at the ask, sell at the bid, after the delays.
"Gross" is after spread and delay but BEFORE fees.
"""
import argparse
import sys
from bisect import bisect_left
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEED_MS, ORDER_MS, build_day  # noqa: E402

from tidewell.config import load_config  # noqa: E402
from tidewell.data.loader import DAY_MS, iter_days  # noqa: E402

IMB_FLOOR = 0.99
IMB_HOLDS = (15, 60)
MOVES = ("ret_60s", "ret_300s")
MOVE_HOLDS = (60, 300)
TOP = 0.99                      # "big" = larger than 99% of the calib week's moves


def trades(t, side, delay, hold_ms, q, day_end):
    """Gross bp of each round trip; t = sorted decision times, side = +1 / -1."""
    ts, bid, ask = q
    times, picked, free = t.tolist(), [], -1.0
    while True:
        i = bisect_left(times, free)
        if i >= len(times) or times[i] + delay + hold_ms >= day_end:
            break
        picked.append(i)
        free = times[i] + hold_ms + 1
    if not picked:
        return np.empty(0)
    s, t_in = side[picked], t[picked] + delay
    a = np.searchsorted(ts, t_in, side="right") - 1
    b = np.searchsorted(ts, t_in + hold_ms, side="right") - 1
    entry = np.where(s > 0, ask[a], bid[a])
    exit_ = np.where(s > 0, bid[b], ask[b])
    return s * (exit_ - entry) / entry * 1e4


def load_week(data, span):
    start, end = span.split(":")
    out = []
    for d in iter_days(data, start, end):
        ts = d.q_ts.astype(np.float64)
        bid, ask, bq, aq = (np.asarray(x, dtype=np.float64) for x in (d.bid, d.ask, d.bid_qty, d.ask_qty))
        tot = bq + aq
        imb = np.divide(bq - aq, tot, out=np.zeros_like(tot), where=tot > 0)
        end_ms = d.day_start_ms + DAY_MS
        hit = np.abs(imb) >= IMB_FLOOR
        res = {("imb", h): trades(ts[hit], np.sign(imb[hit]), FEED_MS + ORDER_MS, h * 1000.0, (ts, bid, ask), end_ms)
               for h in IMB_HOLDS}
        f = build_day(d, ())
        out.append((res, f[["ts", *MOVES]], (ts, bid, ask), end_ms))
        print(f"  {d.day} done", flush=True)
    if not out:
        sys.exit(f"No data found for {span}. Download and convert that week first.")
    return out


def score(week, cuts):
    """One dict of trades per day; the quotes can be dropped after this."""
    days = []
    for res, f, q, end_ms in week:
        t = f.ts.to_numpy(np.float64)
        for c in MOVES:
            x = f[c].to_numpy()
            big = np.abs(x) >= cuts[c]
            for h in MOVE_HOLDS:
                res[c, h] = trades(t[big], np.sign(x[big]), ORDER_MS, h * 1000.0, q, end_ms)
        days.append(res)
    return days


def cell(days, key, fee):
    x = np.concatenate([d[key] for d in days])
    if len(x) < 2:
        return f"{'too few':>29}"
    up = sum(len(d[key]) > 0 and d[key].mean() > fee for d in days)
    return f"{x.mean():>+9.2f} ±{2 * x.std(ddof=1) / len(x) ** .5:<5.2f}{len(x):>7}  {f'{up}/{len(days)}':<5}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--fresh", required=True, nargs="+")
    a = p.parse_args()
    if any(s.split(":")[1] >= "2024-03-01" for s in a.fresh + [a.calib]):
        sys.exit("March 2024 is the final test. Leave it alone.")
    fee = 2 * load_config()["costs"]["taker_fee_bp"]

    week = load_week(a.data, a.calib)
    cuts = {c: float(np.quantile(np.concatenate([np.abs(f[c].to_numpy()) for _, f, _, _ in week]), TOP)) for c in MOVES}
    cols = [("calib " + a.calib.split(":")[0], score(week, cuts))]
    del week
    for span in a.fresh:
        cols.append((span.split(":")[0], score(load_week(a.data, span), cuts)))
    cols.append(("ALL FRESH WEEKS", [d for _, days in cols[1:] for d in days]))

    print("\nFrozen cut-offs: " + ", ".join(f"{c} beyond {v:.1f} bp" for c, v in cuts.items()))
    print(f"Each cell: gross bp per round trip ± 2 standard errors, number of trades, days above the {fee:.2f} bp fee")
    print("Judge the rules on ALL FRESH WEEKS. The calib column flatters the big-move rules.\n")
    print(f"{'rule':>26}" + "".join(f"{n:>29}" for n, _ in cols))
    for key in [("imb", h) for h in IMB_HOLDS] + [(c, h) for c in MOVES for h in MOVE_HOLDS]:
        name = f"imbalance > {IMB_FLOOR}" if key[0] == "imb" else f"follow big {key[0]}"
        print(f"{name + f', {key[1]}s':>26}" + "".join(cell(days, key, fee) for _, days in cols))


if __name__ == "__main__":
    main()
