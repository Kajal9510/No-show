"""Iteration 17: does learning over time really help? A 9-month back-test.

STATIC  : one model trained on data up to Dec 2025 and never updated.
LEARNING: the same recipe retrained at the start of every month on everything known so far,
          with its probability scale re-fitted on the latest month.

In Jan 2026 the hospital opened a new satellite clinic (Sector 82) with different behaviour,
and prepayment keeps rising. The static model has never seen the new clinic.
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import MODELS, REPORTS
from experiments import sample_appts
from modeling import evaluate, fit_temperature, log_iteration, softmax
from train_final import cat_levels, feats_for, params, to_levels
from modeling import load_snapshots

d = load_snapshots()
feats = feats_for(d)
levels = cat_levels(d, feats)
d[feats] = to_levels(d[feats], levels)
d = d[d["scheduled_start"] >= pd.Timestamp("2024-08-01")]
d = sample_appts(d, 0.5, seed=5)
p = dict(params(), learning_rate=0.08)
ROUNDS = 260


def fit(train):
    m = lgb.train(p, lgb.Dataset(train[feats], train["y"]), ROUNDS)
    last = train[train["scheduled_start"] >= train["scheduled_start"].max() - pd.Timedelta(days=30)]
    T = fit_temperature(m.predict(last[feats], raw_score=True), last["y"].values)
    return m, T


months = pd.date_range("2026-01-01", "2026-09-01", freq="MS")
static, T_static = fit(d[d["scheduled_start"] < months[0]])
rows = []
for mth in months:
    nxt = mth + pd.offsets.MonthBegin(1)
    te = d[(d["scheduled_start"] >= mth) & (d["scheduled_start"] < nxt)]
    live, T_live = fit(d[d["scheduled_start"] < mth])
    for name, m, T in [("static", static, T_static), ("learning", live, T_live)]:
        P = softmax(m.predict(te[feats], raw_score=True) / T)
        met = evaluate(te["y"].values, P)
        s82 = (te["location_id"].astype(str) == "LOC_S82").values
        m82 = evaluate(te["y"].values[s82], P[s82]) if s82.sum() > 400 else None
        att = np.isin(te["y"].values[s82], [0, 1])
        rows.append(dict(month=f"{mth:%Y-%m}", model=name, attend_auc=met["attend_auc"], noshow_auc=met["noshow_auc"],
                         logloss=met["multi_logloss"], attend_ece=met["attend_ece"],
                         s82_actual_attend=float(att.mean()) if s82.any() else None,
                         s82_predicted_attend=float(P[s82][:, :2].sum(1).mean()) if s82.any() else None,
                         s82_logloss=m82["multi_logloss"] if m82 else None))
    print(rows[-2]["month"], {r["model"]: round(r["logloss"], 4) for r in rows[-2:]},
          "S82 actual/static/learning:", round(rows[-1]["s82_actual_attend"] or 0, 3),
          round(rows[-2]["s82_predicted_attend"] or 0, 3), round(rows[-1]["s82_predicted_attend"] or 0, 3), flush=True)

res = pd.DataFrame(rows)
res.to_csv(REPORTS / "self_learning_backtest.csv", index=False)
piv = res.pivot(index="month", columns="model", values="logloss")
wins = int((piv["learning"] < piv["static"]).sum())
summary = dict(months=len(piv), learning_wins=wins, avg_logloss_static=float(piv["static"].mean()),
               avg_logloss_learning=float(piv["learning"].mean()),
               avg_auc_static=float(res[res.model == "static"]["attend_auc"].mean()),
               avg_auc_learning=float(res[res.model == "learning"]["attend_auc"].mean()),
               s82_gap_static=float((res[res.model == "static"]["s82_predicted_attend"] - res[res.model == "static"]["s82_actual_attend"]).abs().mean()),
               s82_gap_learning=float((res[res.model == "learning"]["s82_predicted_attend"] - res[res.model == "learning"]["s82_actual_attend"]).abs().mean()))
print(summary)
log_iteration("17_self_learning_backtest",
              "Back-tested 9 months (Jan to Sep 2026). A frozen model vs the same model retrained every month on all outcomes known so far.",
              "You want a model that learns with time. This proves (or disproves) that monthly retraining is worth it, including when a new clinic opens.",
              summary, "", extra=dict(monthly=rows))
