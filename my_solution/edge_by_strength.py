"""Is the imbalance edge concentrated in the strongest signals, or spread evenly?

    .venv/bin/python my_solution/edge_by_strength.py --data data/parquet --start 2023-09-04 --end 2023-09-08

Pretend trades of 1 ETH: when |imbalance| is in the chosen range, trade in its direction
(buy at the ask, sell at the bid, after the feed and order delay), hold for a fixed time,
close at the bid / ask, and only then look for the next trade. "Gross" is therefore after
spread and delay but BEFORE fees. A round trip pays the taker fee twice.
"""
import argparse
from bisect import bisect_left

import numpy as np

from tidewell.config import load_config
from tidewell.data.loader import DAY_MS, iter_days

HOLDS_S = (1, 5, 10, 15, 30, 60)     # 15 s is the average hold in Albers et al. (2025)
BANDS = ((0.0, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 0.999), (0.999, 1.01))
FLOORS = (0.5, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999)


def trades(ts, bid, ask, imb, cond, hold_ms, delay_ms, day_end):
    """Gross bp of each round trip (one trade at a time)."""
    cand = np.flatnonzero(cond)
    if len(cand) == 0:
        return np.empty(0)
    times = ts[cand].tolist()
    picked, free, n = [], -1.0, len(times)
    while True:
        i = bisect_left(times, free)
        if i >= n or times[i] + delay_ms + hold_ms >= day_end:
            break
        picked.append(i)
        free = times[i] + hold_ms + 1
    if not picked:
        return np.empty(0)
    k = cand[np.array(picked)]
    side = np.sign(imb[k])
    t_in = ts[k] + delay_ms
    a = np.searchsorted(ts, t_in, side="right") - 1
    b = np.searchsorted(ts, t_in + hold_ms, side="right") - 1
    entry = np.where(side > 0, ask[a], bid[a])
    exit_ = np.where(side > 0, bid[b], ask[b])
    return side * (exit_ - entry) / entry * 1e4


def main():
    p = argparse.ArgumentParser()
    for name in ("--data", "--start", "--end"):
        p.add_argument(name, required=True)
    a = p.parse_args()
    cfg = load_config()
    delay = float(cfg["latency"]["feed_delay_ms"] + cfg["latency"]["order_delay_ms"])
    fee_rt = 2 * cfg["costs"]["taker_fee_bp"]
    ranges = list(dict.fromkeys(list(BANDS) + [(f, 1.01) for f in FLOORS]))   # no range counted twice
    res = {(r, h): [] for r in ranges for h in HOLDS_S}
    days = 0
    for d in iter_days(a.data, a.start, a.end):
        ts = d.q_ts.astype(np.float64)
        bid, ask, bq, aq = (np.asarray(x, dtype=np.float64) for x in (d.bid, d.ask, d.bid_qty, d.ask_qty))
        tot = bq + aq
        imb = np.divide(bq - aq, tot, out=np.zeros_like(tot), where=tot > 0)
        s = np.abs(imb)
        for r in ranges:
            cond = (s >= r[0]) & (s < r[1]) & (imb != 0)
            for h in HOLDS_S:
                res[r, h].append(trades(ts, bid, ask, imb, cond, h * 1000.0, delay, d.day_start_ms + DAY_MS))
        days += 1
        print(f"  {d.day} done", flush=True)

    def table(title, rs, label):
        print(f"\n{title}")
        print(f"{'|imbalance|':>15}" + "".join(f"{str(h) + 's hold':>24}" for h in HOLDS_S))
        for r in rs:
            line = f"{label(r):>15}"
            for h in HOLDS_S:
                x = np.concatenate(res[r, h])
                if len(x) < 30:
                    line += f"{'too few':>24}"
                    continue
                up = sum(len(y) > 0 and y.mean() > fee_rt for y in res[r, h])
                line += f"{x.mean():>+8.2f} ±{2 * x.std() / len(x) ** .5:<4.2f}{len(x) / days:>6.0f}/d {up}/{days}"
            print(line)

    print(f"\nEach cell: gross bp per ROUND TRIP ± 2 standard errors, trades per day, days above the fee."
          f"\nFee line: {fee_rt:.2f} bp per round trip. Gross must be above it to make money.")
    table("A) BY STRENGTH BAND: does the edge climb as the signal gets stronger?", BANDS,
          lambda r: f"{r[0]:g} to {min(r[1], 1):g}")
    table("B) KEEP ONLY SIGNALS ABOVE X: what filtering would leave", [(f, 1.01) for f in FLOORS],
          lambda r: f"above {r[0]:g}")


if __name__ == "__main__":
    main()
