"""
Two-model weekly signal for SG banks.

1. Pivot model  — P(low) / P(high): is this week inside a ZigZag pivot zone?
2. Crash model  — P(crash): will the low over the next CRASH_HORIZON weeks be
   at least CRASH_DD below this week's close?

Both are logistic regressions retrained every January on rows whose labels
were already known at the cutoff (pivot: known_date; crash: date + horizon).
Buy signal = high P(low) AND low P(crash). Nearest historical analogues use
Euclidean distance weighted by |coefficient| of the latest model.

Run:
    py -m skills.pivot_model   -> console report + output/sg_banks_pivot_model.html
"""
import os
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from skills.pivot_labels import build_labels
from skills.weekly_features import ALL_FEATURES, FEATURES, NEW_GROUPS, build_features
from skills.zigzag import OUTPUT_DIR

TICKERS = ["D05.SI", "O39.SI", "U11.SI"]
EVAL_START = 2008
FWD = [4, 8, 13]
K_NEIGHBOURS = 10
CRISIS_YEARS = [2008, 2009]
CRASH_HORIZON = 8
CRASH_DD = 0.10
TOP_Q = 0.9

FEATURE_SETS = {"base12": FEATURES}
FEATURE_SETS.update({f"base12+{g}": FEATURES + cols for g, cols in NEW_GROUPS.items()})
FEATURE_SETS["all"] = ALL_FEATURES
MAIN_SET = "all"

STRESS = {
    "2008 GFC": ("2008-06-01", "2009-03-31"),
    "2011 euro crisis": ("2011-07-01", "2011-12-31"),
    "2015-16 selloff": ("2015-05-01", "2016-02-29"),
    "2020 covid": ("2020-02-01", "2020-05-31"),
    "2025 tariff": ("2025-03-01", "2025-05-31"),
    "2026 Q4": ("2026-09-01", "2026-11-30"),
}


def make_dataset(label_mode="zone"):
    feats = build_features(TICKERS)
    labels = build_labels(TICKERS, mode=label_mode)
    df = feats.merge(labels, on=["date", "ticker"], how="left")
    df["label"] = df["label"].fillna("unlabelled")
    df["weight"] = df["weight"].fillna(0.0)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = df.groupby("ticker")
    for n in FWD:
        df[f"fwd{n}"] = g["close"].transform(lambda c: c.shift(-n) / c - 1)
    future_low = g["low"].transform(
        lambda s: s[::-1].rolling(CRASH_HORIZON, min_periods=CRASH_HORIZON).min()[::-1].shift(-1))
    df["fwd_mdd"] = future_low / df["close"] - 1
    df["crash"] = np.where(df["fwd_mdd"].isna(), np.nan, (df["fwd_mdd"] <= -CRASH_DD).astype(float))
    df["crash_known"] = df["date"] + pd.Timedelta(weeks=CRASH_HORIZON)
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def _pct_cols(cols):
    return [f"{c}_pct" for c in cols]


def _raw_frame(df, cols):
    raw = df[cols].copy()
    if "vix_lvl" in raw:
        raw["vix_lvl"] = np.log(raw["vix_lvl"])
    return raw


class ScaledLogit:
    """Logistic regression on standardized, clipped raw features.

    Rolling percentiles saturate in extreme regimes (VIX 30 and 80 can both rank
    ~1.0 over 3 years), which hides exactly what a crash model needs.
    """

    def __init__(self, C=0.3, clip=4.0):
        self.C, self.clip = C, clip

    def fit(self, X, y, sample_weight=None):
        self.scaler = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit(self.transform(X), y, sample_weight=sample_weight)
        self.coef_ = self.lr.coef_
        return self

    def transform(self, X):
        return np.clip(self.scaler.transform(np.asarray(X, dtype=float)), -self.clip, self.clip)

    def predict_proba(self, X):
        return self.lr.predict_proba(self.transform(X))


def _walk_forward(df, cols, y, pos_weight, trainable, known, eval_start=EVAL_START,
                  train_start=None, window_years=None, exclude_years=(), half_life_years=None,
                  raw=False):
    X_all = _raw_frame(df, cols) if raw else df[_pct_cols(cols)]
    usable = X_all.notna().all(axis=1)
    score = np.full(len(df), np.nan)
    models = {}
    for year in range(eval_start, df["date"].dt.year.max() + 1):
        cut = pd.Timestamp(f"{year}-01-01")
        train = usable & trainable & (known <= cut) & (df["date"] < cut)
        if train_start:
            train &= df["date"] >= pd.Timestamp(train_start)
        if window_years:
            train &= df["date"] >= cut - pd.DateOffset(years=window_years)
        if exclude_years:
            train &= ~df["date"].dt.year.isin(exclude_years)
        test = usable & (df["date"].dt.year == year)
        ytr = y[train.to_numpy()]
        w = np.where(ytr, pos_weight[train.to_numpy()], 1.0)
        if half_life_years:
            age = (cut - df.loc[train, "date"]).dt.days.to_numpy() / 365.25
            w = w * 0.5 ** (age / half_life_years)
        m = ScaledLogit() if raw else LogisticRegression(max_iter=2000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X_all[train].to_numpy(), ytr, sample_weight=w)
        score[test.to_numpy()] = m.predict_proba(X_all[test].to_numpy())[:, 1]
        models[year] = m
    return score, models


def walk_forward(df, cols, target, **kw):
    """Pivot-zone model: P(week is in a `target` zone)."""
    y = (df["label"] == target).to_numpy()
    return _walk_forward(df, cols, y, df["weight"].to_numpy(),
                         df["label"].isin(["high", "low", "none"]), df["known_date"], **kw)


def crash_walk_forward(df, cols, raw=True, **kw):
    """Crash model: P(low over next CRASH_HORIZON weeks <= -CRASH_DD)."""
    y = (df["crash"] == 1).to_numpy()
    return _walk_forward(df, cols, y, np.ones(len(df)), df["crash"].notna(), df["crash_known"],
                         raw=raw, **kw)


def _model_space(df, cols, model):
    """Feature matrix in the space the model was fitted on, and its neutral point."""
    if isinstance(model, ScaledLogit):
        return model.transform(_raw_frame(df, cols)), 0.0
    return df[_pct_cols(cols)].to_numpy(), 0.5


def auc(score, truth):
    m = ~np.isnan(score)
    s, y = score[m], truth[m]
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fwd_stats(rows, n=8):
    """Forward n-week return stats (%) of the given signal rows."""
    r = rows[f"fwd{n}"].dropna() * 100
    if r.empty:
        return {"n": len(rows), f"fwd{n} mean": np.nan, f"fwd{n} min": np.nan,
                f"fwd{n} max": np.nan, "win%": np.nan}
    return {"n": len(rows), f"fwd{n} mean": r.mean(), f"fwd{n} min": r.min(),
            f"fwd{n} max": r.max(), "win%": (r > 0).mean() * 100}


def evaluate(df, score, target, eval_start=EVAL_START):
    ev = df.assign(s=score)
    ev = ev[(ev["date"].dt.year >= eval_start) & ev["s"].notna()]
    lab = ev[ev["label"].isin(["high", "low", "none"])]
    top = ev[ev["s"] >= ev["s"].quantile(TOP_Q)]
    crisis = top["date"].dt.year.isin(CRISIS_YEARS)
    res = {"AUC": auc(lab["s"].to_numpy(), (lab["label"] == target).to_numpy()),
           "precision%": (top["label"] == target).mean() * 100}
    res.update(fwd_stats(top))
    res["fwd8 mean ex-crisis"] = top.loc[~crisis, "fwd8"].mean() * 100
    res["fwd8 mean 2008-09"] = top.loc[crisis, "fwd8"].mean() * 100
    return res


def decile_table(df, score, truth_col, truth_val=None):
    ev = df.assign(s=score)
    ev = ev[(ev["date"].dt.year >= EVAL_START) & ev["s"].notna()].copy()
    ev["decile"] = pd.qcut(ev["s"].rank(method="first"), 10, labels=range(1, 11))
    hit = (ev[truth_col] == truth_val) if truth_val is not None else (ev[truth_col] == 1)
    ev["hit"] = hit
    t = ev.groupby("decile", observed=True).agg(
        P=("s", "mean"), n=("s", "size"),
        fwd8_mean=("fwd8", lambda s: s.mean() * 100),
        fwd8_min=("fwd8", lambda s: s.min() * 100),
        fwd8_max=("fwd8", lambda s: s.max() * 100),
        win8=("fwd8", lambda s: (s.dropna() > 0).mean() * 100),
        hit_rate=("hit", lambda s: s.mean() * 100),
    )
    return t.round(2)


def signal_rules(ev):
    """Candidate buy rules; thresholds are quantiles over the evaluation period."""
    top_low = ev["p_low"] >= ev["p_low"].quantile(TOP_Q)
    combo = ev["p_low"] * (1 - ev["p_crash"])
    return {
        "P(low) top10%": top_low,
        "P(low) top10% & P(crash) < median": top_low & (ev["p_crash"] < ev["p_crash"].quantile(0.5)),
        "P(low) top10% & P(crash) < 70th pct": top_low & (ev["p_crash"] < ev["p_crash"].quantile(0.7)),
        "P(low)*(1-P(crash)) top10%": combo >= combo.quantile(TOP_Q),
        "P(low) top10% & STI above 40w MA": top_low & (ev["sti_dev_ma40"] > 0),
        "P(low) top10% & STI 40w MA rising": top_low & (ev["sti_ma40_slope8"] > 0),
        "all weeks": pd.Series(True, index=ev.index),
    }


def neighbours(df, i, cols, model, pool_mask, k=K_NEIGHBOURS):
    X, _ = _model_space(df, cols, model)
    w = np.abs(model.coef_[0])
    pool = pool_mask & (df["date"] < df.at[i, "date"]).to_numpy() & ~np.isnan(X).any(axis=1)
    idx = np.where(pool)[0]
    d = np.sqrt((w * (X[idx] - X[i]) ** 2).sum(axis=1))
    return df.loc[idx[np.argsort(d)[:k]]]


def drivers(df, i, cols, model, n=4):
    X, neutral = _model_space(df.loc[[i]], cols, model)
    x = X[0].astype(float)
    contrib = model.coef_[0] * (x - neutral)
    order = np.argsort(-np.abs(contrib))[:n]
    unit = "z" if neutral == 0.0 else "pct"
    return ", ".join(f"{cols[j]} {unit} {x[j]:+.2f}({contrib[j]:+.2f})" for j in order)


def build_chart(df, p_high, p_low, p_crash):
    ev = df.assign(p_high=p_high, p_low=p_low, p_crash=p_crash)
    parts = []
    for t in TICKERS:
        d = ev[ev["ticker"] == t]
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.5, 0.25, 0.25],
                            vertical_spacing=0.04)
        fig.add_trace(go.Scatter(x=d["date"], y=d["close"], name="Adj close",
                                 line=dict(color="#455A64", width=1.2)), row=1, col=1)
        for lab, color in [("high", "#D32F2F"), ("low", "#2E7D32")]:
            z = d[d["label"] == lab]
            fig.add_trace(go.Scatter(x=z["date"], y=z["close"], mode="markers", name=f"{lab} zone",
                                     marker=dict(color=color, size=4 + 6 * z["weight"], opacity=0.75)),
                          row=1, col=1)
        fig.add_trace(go.Scatter(x=d["date"], y=d["p_high"], name="P(high)",
                                 line=dict(color="#D32F2F", width=1.2)), row=2, col=1)
        fig.add_trace(go.Scatter(x=d["date"], y=-d["p_low"], name="−P(low)",
                                 line=dict(color="#2E7D32", width=1.2),
                                 customdata=d["p_low"], hovertemplate="P(low) %{customdata:.2f}"),
                      row=2, col=1)
        fig.add_hline(y=0, line_color="#9E9E9E", line_width=0.8, row=2, col=1)
        fig.add_trace(go.Scatter(x=d["date"], y=d["p_crash"], name="P(crash)",
                                 line=dict(color="#EF6C00", width=1.2), fill="tozeroy",
                                 fillcolor="rgba(239,108,0,0.12)"), row=3, col=1)
        fig.update_yaxes(type="log", title_text="SGD (adj, log)", row=1, col=1)
        fig.update_yaxes(title_text="Pivot prob.", row=2, col=1)
        fig.update_yaxes(title_text="Crash prob.", range=[0, 1], row=3, col=1)
        fig.update_layout(
            title=f"{t} — pivot zones, P(high)/P(low) and P(crash: {CRASH_HORIZON}w low ≤ −{CRASH_DD:.0%})",
            template="plotly_white", height=760, hovermode="x unified",
            legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
            margin=dict(l=55, r=20, t=90, b=30))
        parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if not parts else False))
    html = ("<html><head><meta charset='utf-8'><title>SG banks pivot model</title></head>"
            "<body style='font-family:sans-serif;max-width:1400px;margin:auto'>"
            + "".join(parts) + "</body></html>")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, "sg_banks_pivot_model.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    return out


def _fmt_neighbours(nb, extra):
    return "; ".join(f"{r.ticker} {r.date.date()} {extra(r)} fwd8 {r.fwd8 * 100:+.1f}%"
                     for r in nb.itertuples())


def main():
    pd.set_option("display.width", 240)
    df = make_dataset("zone")
    cols = FEATURE_SETS[MAIN_SET]

    p_low, m_low = walk_forward(df, cols, "low")
    p_high, m_high = walk_forward(df, cols, "high")
    p_crash, m_crash = crash_walk_forward(df, cols)
    last_year = max(m_low)

    print(f"=== Pivot model ({MAIN_SET}), walk-forward {EVAL_START}+, top-decile signal weeks ===")
    print(pd.DataFrame({f"P({t})": evaluate(df, s, t) for t, s in
                        [("low", p_low), ("high", p_high)]}).T.round(2).to_string())

    ev = df.assign(p_low=p_low, p_high=p_high, p_crash=p_crash)
    ev = ev[(ev["date"].dt.year >= EVAL_START) & ev["p_crash"].notna()]
    known = ev["crash"].notna()
    print(f"\n=== Crash model ({MAIN_SET}): base rate {ev.loc[known, 'crash'].mean() * 100:.1f}%, "
          f"AUC {auc(ev.loc[known, 'p_crash'].to_numpy(), (ev.loc[known, 'crash'] == 1).to_numpy()):.3f} ===")
    print(decile_table(df, p_crash, "crash").rename(columns={"hit_rate": "crash%"}).to_string())

    print("\n=== Deciles of P(low) ===")
    print(decile_table(df, p_low, "label", "low").rename(columns={"hit_rate": "in_zone%"}).to_string())

    print(f"\n=== Buy rules, {EVAL_START}+ (fwd8 in %, crash% = share followed by >={CRASH_DD:.0%} drop) ===")
    rules = signal_rules(ev)
    rows = {}
    for name, mask in rules.items():
        sig = ev[mask]
        r = fwd_stats(sig)
        r["in_low_zone%"] = (sig["label"] == "low").mean() * 100
        r["crash%"] = sig["crash"].mean() * 100
        r["fwd8 mean ex-crisis"] = sig.loc[~sig["date"].dt.year.isin(CRISIS_YEARS), "fwd8"].mean() * 100
        rows[name] = r
    print(pd.DataFrame(rows).T.round(2).to_string())

    for name in ["P(low) top10%", "P(low) top10% & P(crash) < median",
                 "P(low) top10% & STI above 40w MA", "P(low) top10% & STI 40w MA rising"]:
        mask = rules[name]
        print(f"\n--- Stress windows: {name} ---")
        st = {}
        for w, (a, b) in STRESS.items():
            win = ev[(ev["date"] >= a) & (ev["date"] <= b)]
            sig = win[mask.loc[win.index]]
            r = fwd_stats(sig)
            r["first signal"] = sig["date"].min().date() if len(sig) else None
            r["window fwd8 mean"] = win["fwd8"].mean() * 100
            st[w] = r
        print(pd.DataFrame(st).T.round(2).to_string())

    print(f"\n=== Coefficients of {last_year} models (pivot: 0-1 percentile features; crash: z-scores) ===")
    coefs = pd.DataFrame({"P(low)": m_low[last_year].coef_[0], "P(high)": m_high[last_year].coef_[0],
                          "P(crash)": m_crash[last_year].coef_[0]}, index=cols).round(2)
    print(coefs.sort_values("P(crash)", ascending=False).to_string())

    hist = {k: v[ev.index] for k, v in [("low", p_low), ("high", p_high), ("crash", p_crash)]}
    print("\n=== Latest week ===")
    for t in TICKERS:
        i = df.index[df["ticker"] == t][-1]
        print(f"\n{t} {df.at[i, 'date'].date()} close {df.at[i, 'close']:.2f}  "
              f"STI vs 40w MA {df.at[i, 'sti_dev_ma40'] * 100:+.1f}%, "
              f"40w MA 8w slope {df.at[i, 'sti_ma40_slope8'] * 100:+.1f}%, VIX {df.at[i, 'vix_lvl']:.1f}")
        for name, s, m in [("low", p_low, m_low), ("high", p_high, m_high), ("crash", p_crash, m_crash)]:
            print(f"  P({name}) {s[i]:.2f} (historical pct {np.nanmean(hist[name] < s[i]) * 100:.0f}%), "
                  f"drivers: {drivers(df, i, cols, m[last_year])}")
        lab_pool = (df["label"].isin(["high", "low", "none"]) & (df["known_date"] <= df.at[i, "date"])).to_numpy()
        nb = neighbours(df, i, cols, m_low[last_year], lab_pool)
        print("  nearest (low-model weights): " + _fmt_neighbours(
            nb, lambda r: r.label + ("" if r.label == "none" else f"({r.weight:.2f})")))
        crash_pool = (df["crash"].notna() & (df["crash_known"] <= df.at[i, "date"])).to_numpy()
        nb = neighbours(df, i, cols, m_crash[last_year], crash_pool)
        print("  nearest (crash-model weights): " + _fmt_neighbours(
            nb, lambda r: f"mdd8 {r.fwd_mdd * 100:+.1f}%"))

    print("\nChart:", build_chart(df, p_high, p_low, p_crash))


if __name__ == "__main__":
    main()
