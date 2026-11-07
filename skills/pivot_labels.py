"""
Pivot-zone labels on weekly bars.

Each confirmed ZigZag pivot gets a zone of weeks labelled 'high' or 'low':
  - time window [-PRE, +POST] weeks around the pivot week
  - never extends past half the distance to the neighbouring pivots
  - weekly close must be within `band` of the pivot price (pivot week always kept)
  - weight decays linearly with distance: 1 - DECAY * |offset|

`known_date` is the first week the label could have been known (confirmation of
the next pivot at or after the week); walk-forward models may only train on
rows with known_date <= the prediction week.

mode='point' labels only the pivot week itself (control experiment).
"""
import numpy as np
import pandas as pd

from skills.zigzag import load_weekly, zigzag

THRESHOLD = 0.10
PRE, POST = 2, 1
DECAY = 0.25
BAND = 0.04


def label_weeks(weekly, threshold=THRESHOLD, mode="zone", band=BAND):
    piv = zigzag(weekly, threshold)
    piv = piv[piv["confirmed"]].iloc[1:].reset_index(drop=True)
    idx = weekly.index
    n = len(idx)
    close = weekly["close"].values
    pos = idx.get_indexer(piv["date"])
    cpos = idx.get_indexer(piv["confirm_date"])

    out = pd.DataFrame(index=idx)
    out["label"] = "none"
    out["weight"] = 0.0
    out["offset"] = np.nan
    out["pivot_id"] = -1
    out["known_date"] = pd.NaT

    for k, (p, t, price) in enumerate(zip(pos, piv["type"], piv["price"])):
        if mode == "point":
            lo, hi = p, p
        else:
            left = pos[k - 1] if k > 0 else p - PRE
            right = pos[k + 1] if k + 1 < len(pos) else p + POST
            lo = max(p - PRE, p - (p - left) // 2)
            hi = min(p + POST, p + (right - p) // 2, n - 1)
        for i in range(lo, hi + 1):
            off = i - p
            if off != 0:
                near = close[i] >= price * (1 - band) if t == "high" else close[i] <= price * (1 + band)
                if not near:
                    continue
            out.iloc[i, out.columns.get_loc("label")] = t
            out.iloc[i, out.columns.get_loc("weight")] = 1 - DECAY * abs(off)
            out.iloc[i, out.columns.get_loc("offset")] = off
            out.iloc[i, out.columns.get_loc("pivot_id")] = k

    # label of week i is settled once the first pivot at/after i is confirmed
    next_pivot = np.searchsorted(pos, np.arange(n), side="left")
    for i in range(n):
        j = next_pivot[i]
        if j < len(pos):
            out.iloc[i, out.columns.get_loc("known_date")] = idx[cpos[j]]

    first, last = (pos[0] - PRE, pos[-1] + POST) if len(pos) else (n, -1)
    out = out.iloc[max(first, 0): last + 1]
    return out.reset_index().rename(columns={"index": "date"}), piv


def build_labels(tickers, threshold=THRESHOLD, mode="zone"):
    frames = []
    for t in tickers:
        lab, _ = label_weeks(load_weekly(t), threshold, mode)
        lab.insert(1, "ticker", t)
        lab["pivot_id"] = np.where(lab["pivot_id"] >= 0, t + ":" + lab["pivot_id"].astype(str), "")
        frames.append(lab)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    banks = ["D05.SI", "O39.SI", "U11.SI"]
    for mode in ["zone", "point"]:
        lab = build_labels(banks, mode=mode)
        counts = lab.groupby(["ticker", "label"]).size().unstack(fill_value=0)
        print(f"\n=== mode={mode} ===")
        print(counts.to_string())
        print("share:", (lab["label"].value_counts(normalize=True) * 100).round(1).to_dict())
    zone = build_labels(banks, mode="zone")
    print("\nOffsets kept in zones:")
    print(zone[zone.label != "none"].groupby(["label", "offset"]).size().unstack(fill_value=0).to_string())
