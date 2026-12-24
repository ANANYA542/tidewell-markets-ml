"""Features and labels: one row per second of market time.

    python my_solution/features.py --data data/parquet --start 2023-09-04 --end 2023-09-08 --out f.parquet

Timing rules (the same ones the simulator uses)
  * a row at `ts` uses only events that had ARRIVED by ts (exchange time + feed delay <= ts)
  * a decision made at ts reaches the exchange at ts + order delay, so labels start there
    and not at ts: a move that happens before our order lands is not ours to earn
  * every feature is a difference of running totals taken once per second, so the live
    strategy can keep the same numbers with a few additions per event
"""
import argparse

import numpy as np
import pandas as pd

from tidewell.config import load_config
from tidewell.data.loader import DAY_MS, iter_days, merge_stream

_LAT = load_config()["latency"]
FEED_MS = float(_LAT["feed_delay_ms"])
ORDER_MS = float(_LAT["order_delay_ms"])
SAMPLE_MS = 1000
HORIZONS_S = (10, 30, 60, 300)      # look-ahead of the labels, seconds
WARMUP_S = 300                      # longest look-back; no rows before it is full


def _ratio(num, den):
    """num / den, and 0 where nothing happened in the window."""
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def build_day(d, horizons_s=HORIZONS_S):
    kind, ts, f1, f2, f3, f4 = merge_stream(d)
    quote = kind == 0
    if not quote.any():
        return pd.DataFrame()

    # ---- quotes, on the clock of when they reached us
    q_arr = ts[quote] + FEED_MS
    bid, bq, ask, aq = (f[quote].astype(np.float64) for f in (f1, f2, f3, f4))

    # order flow at the best prices (Cont, Kukanov, Stoikov): + is buying interest arriving
    flow = np.zeros(len(bid))
    flow[1:] = ((bid[1:] >= bid[:-1]) * bq[1:] - (bid[1:] <= bid[:-1]) * bq[:-1]
                - (ask[1:] <= ask[:-1]) * aq[1:] + (ask[1:] >= ask[:-1]) * aq[:-1])
    c_flow = np.concatenate([[0.0], np.cumsum(flow)])
    c_aflow = np.concatenate([[0.0], np.cumsum(np.abs(flow))])

    # ---- trades: buyer_maker == 1 means the aggressive side was a seller
    trade = ~quote
    t_arr = ts[trade] + FEED_MS
    qty = f2[trade].astype(np.float64)
    c_sgn = np.concatenate([[0.0], np.cumsum(np.where(f3[trade] == 1.0, -qty, qty))])
    c_qty = np.concatenate([[0.0], np.cumsum(qty)])

    # ---- one-second grid; nq / nt = how many quotes / trades had arrived by each grid time
    grid = np.arange(d.day_start_ms + SAMPLE_MS, d.day_start_ms + DAY_MS, SAMPLE_MS, dtype=np.int64)
    nq = np.searchsorted(q_arr, grid, side="right")
    nt = np.searchsorted(t_arr, grid, side="right")
    seen = nq > 0
    grid, nq, nt = grid[seen], nq[seen], nt[seen]
    k = nq - 1
    mid = 0.5 * (bid[k] + ask[k])
    logm = np.log(mid)
    c_sq = np.concatenate([[0.0], np.cumsum(np.diff(logm) ** 2)])

    rows = np.arange(WARMUP_S, len(grid))
    if len(rows) == 0:
        return pd.DataFrame()

    def win(c, n, w):                       # total over the last w seconds
        return c[n[rows]] - c[n[rows - w]]

    b, a, qb, qa, m = bid[k][rows], ask[k][rows], bq[k][rows], aq[k][rows], mid[rows]
    out = {"ts": grid[rows]}
    out["imb"] = _ratio(qb - qa, qb + qa)
    out["spread_bp"] = (a - b) / m * 1e4
    for w in (1, 10, 60):
        out[f"ofi_{w}s"] = _ratio(win(c_flow, nq, w), win(c_aflow, nq, w))
    for w in (10, 60, 300):
        out[f"tfi_{w}s"] = _ratio(win(c_sgn, nt, w), win(c_qty, nt, w))
    for w in (10, 60, 300):
        out[f"ret_{w}s"] = (logm[rows] - logm[rows - w]) * 1e4
    for w in (60, 300):
        out[f"vol_{w}s"] = np.sqrt((c_sq[rows] - c_sq[rows - w]) / w) * 1e4   # bp per sqrt(second)

    # ---- labels: mid return in bp, from when our order lands, on the true exchange book
    x_ts = d.q_ts.astype(np.float64)
    x_mid = 0.5 * (d.bid.astype(np.float64) + d.ask.astype(np.float64))

    def mid_at(t):
        return x_mid[np.clip(np.searchsorted(x_ts, t, side="right") - 1, 0, None)]

    t0 = grid[rows] + ORDER_MS
    for h in horizons_s:
        t1 = t0 + h * 1000
        lab = (mid_at(t1) / mid_at(t0) - 1) * 1e4
        lab[t1 >= d.day_start_ms + DAY_MS] = np.nan
        out[f"label_ret_{h}s"] = lab
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    for name in ("--data", "--start", "--end", "--out"):
        p.add_argument(name, required=True)
    a = p.parse_args()
    parts = [build_day(d) for d in iter_days(a.data, a.start, a.end)]
    pd.concat(parts, ignore_index=True).to_parquet(a.out)


if __name__ == "__main__":
    main()
