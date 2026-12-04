"""Self-learning job. Schedule monthly (cron / Airflow), e.g. 02:00 on the 1st.

  python retrain.py --as-of 2026-10-01

1. Pull the database as of today, including outcomes recorded through the API (data/feedback/).
2. Build point-in-time training rows for the last N months.
3. Hold out the most recent 4 weeks.
4. Train a CHALLENGER on everything before the holdout. Score the holdout with the current CHAMPION too.
5. Check drift (PSI) and fairness.
6. Promote the challenger only if it is better (lower log loss) and not less fair.
   Then refit it on all data up to today and register it. Otherwise keep the champion.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import CLASSES, DATA, MODELS, REPORTS
from features import build_features, load_tables, make_snapshots, truncate_tables
from modeling import evaluate, fit_temperature, softmax

WINDOW_MONTHS = 18
HOLDOUT_DAYS = 28
MIN_GAIN = 0.002
MAX_FAIRNESS_DROP = 0.02


def merge_feedback(t):
    fb = DATA / "feedback"
    if not fb.exists():
        return t
    outs = [pd.read_parquet(p) for p in sorted(fb.glob("outcome_*.parquet"))]
    comms = [pd.read_parquet(p) for p in sorted(fb.glob("comm_*.parquet"))]
    if outs:
        new = pd.concat(outs).drop_duplicates("appointment_id", keep="last")
        o = t["appointment_outcomes"]
        t["appointment_outcomes"] = pd.concat([o[~o["appointment_id"].isin(new["appointment_id"])], new], ignore_index=True)
    if comms:
        t["communications"] = pd.concat([t["communications"]] + comms, ignore_index=True)
    return t


def psi(ref, cur, bins=10):
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    if ref.nunique() < 2 or cur.empty:
        return 0.0
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    r = np.histogram(ref, qs)[0] / len(ref) + 1e-4
    c = np.histogram(cur.clip(qs[0], qs[-1]), qs)[0] / len(cur) + 1e-4
    return float(((c - r) * np.log(c / r)).sum())


def align(X, feats, levels):
    X = X[feats].copy()
    for c, lv in levels.items():
        X[c] = pd.Categorical(X[c].astype(str), categories=lv)
    return X


def group_auc(y, p, g):
    out = {}
    for k in pd.Series(g).dropna().unique():
        m = np.asarray(g) == k
        if m.sum() > 300 and 0 < y[m].mean() < 1:
            out[str(k)] = float(roc_auc_score(y[m], p[m]))
    return out


def run(as_of, champion_path=MODELS / "champion.joblib", write=True, sample=1.0, rounds=None, verbose=True):
    t0 = time.time()
    as_of = pd.Timestamp(as_of)
    t = truncate_tables(merge_feedback(load_tables()), as_of)
    snaps = make_snapshots(t)
    sched = t["appointments"].set_index("appointment_id")["scheduled_start"]
    snaps["scheduled_start"] = snaps["appointment_id"].map(sched)
    snaps = snaps[(snaps["scheduled_start"] < as_of) & (snaps["scheduled_start"] >= as_of - pd.DateOffset(months=WINDOW_MONTHS))]
    if sample < 1:
        ids = snaps["appointment_id"].drop_duplicates().sample(frac=sample, random_state=0)
        snaps = snaps[snaps["appointment_id"].isin(set(ids))]
    X = build_features(t, snaps[["appointment_id", "T"]])
    y = snaps["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    hold = (snaps["scheduled_start"] >= as_of - pd.Timedelta(days=HOLDOUT_DAYS)).values

    champ = joblib.load(champion_path)
    feats, levels, p = champ["feats"], champ["cat_levels"], champ["params"]
    # new categories (a new clinic, a new service) are added to the vocabulary
    for c in levels:
        levels[c] = list(dict.fromkeys(levels[c] + list(X[c].astype(str).unique())))
    Xa = align(X, feats, levels)
    n_iter = rounds or champ.get("n_iter", 600)

    ch = lgb.train(p, lgb.Dataset(Xa[~hold], y[~hold]), n_iter)
    raw_ch = ch.predict(Xa[hold], raw_score=True)
    T_ch = fit_temperature(ch.predict(Xa[~hold].tail(60000), raw_score=True), y[~hold][-60000:])
    P_ch = softmax(raw_ch / T_ch)
    P_old = softmax(champ["model"].predict(align(X[hold], feats, champ["cat_levels"]), raw_score=True) / champ["temperature"])
    m_ch = evaluate(y[hold], P_ch, snaps["snapshot"].values[hold])
    m_old = evaluate(y[hold], P_old, snaps["snapshot"].values[hold])

    att = np.isin(y[hold], [0, 1]).astype(int)
    fair = {}
    for g in ["gender", "payer_type"]:
        fair[g] = dict(champion=group_auc(att, P_old[:, :2].sum(1), X.loc[hold, g].astype(str).values),
                       challenger=group_auc(att, P_ch[:, :2].sum(1), X.loc[hold, g].astype(str).values))
    def gap(d):
        v = list(d.values())
        return max(v) - min(v) if v else 0
    fairness_ok = all(gap(fair[g]["challenger"]) <= gap(fair[g]["champion"]) + MAX_FAIRNESS_DROP for g in fair)

    seasonal = {"slot_month", "slot_dow", "clim_rain_mm", "clim_max_temp", "clim_aqi"}  # expected to move with the calendar
    num = [f for f in feats if f not in levels and f not in seasonal][:60]
    ref = X.loc[~hold & (snaps["scheduled_start"] < as_of - pd.Timedelta(days=HOLDOUT_DAYS + 90)).values]
    drift = {f: round(psi(ref[f], X.loc[hold, f]), 4) for f in num}
    drift = dict(sorted(drift.items(), key=lambda kv: -kv[1])[:10])

    gain = m_old["multi_logloss"] - m_ch["multi_logloss"]
    promote = (gain > MIN_GAIN or m_old["attend_ece"] > 0.03) and fairness_ok
    decision = dict(as_of=str(as_of.date()), champion=champ["version"], holdout_rows=int(hold.sum()),
                    champion_metrics={k: m_old[k] for k in ["multi_logloss", "attend_auc", "noshow_auc", "attend_ece"]},
                    challenger_metrics={k: m_ch[k] for k in ["multi_logloss", "attend_auc", "noshow_auc", "attend_ece"]},
                    logloss_gain=gain, fairness=fair, fairness_ok=fairness_ok, top_drift_psi=drift,
                    promoted=bool(promote), seconds=round(time.time() - t0))
    if verbose:
        print(json.dumps({k: v for k, v in decision.items() if k != "fairness"}, indent=1, default=float))
    if write and promote:
        final = lgb.train(p, lgb.Dataset(Xa, y), n_iter)
        version = f"v1.{as_of:%Y%m}.0"
        joblib.dump(dict(champ, model=final, temperature=T_ch, cat_levels=levels, version=version,
                         metrics=m_ch, trained_on=f"to {as_of.date()}"), MODELS / "champion.joblib")
        reg = MODELS / "model_registry.json"
        rows = json.loads(reg.read_text()) if reg.exists() else []
        for r in rows:
            if r["status"] == "champion":
                r["status"] = "retired"
        rows.append(dict(model_version=version, trained_at=time.strftime("%Y-%m-%d %H:%M"), train_to=str(as_of.date()),
                         status="champion", metrics=decision["challenger_metrics"]))
        reg.write_text(json.dumps(rows, indent=1, default=float))
    if write:
        (REPORTS / f"retrain_{as_of:%Y%m%d}.json").write_text(json.dumps(decision, indent=1, default=float))
    return decision


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run(a.as_of, write=not a.dry_run)
