"""Shared modelling helpers: data splits, feature groups, metrics, calibration."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from config import CLASSES, DATA, REPORTS

TRAIN_FROM = pd.Timestamp("2024-08-01")   # first 4 months are warm-up so history features exist
VALID_FROM = pd.Timestamp("2026-03-01")
TEST_FROM = pd.Timestamp("2026-06-01")
ATTEND = [0, 1]           # indexes in CLASSES
WASTED = [2, 3]           # no_show + late_cancel = slot nobody uses

META = ["appointment_id", "snapshot", "T", "label", "scheduled_start"]


def load_snapshots():
    d = pd.read_parquet(DATA / "training_snapshots.parquet")
    a = pd.read_parquet(DATA / "appointments.parquet", columns=["appointment_id", "scheduled_start"])
    d = d.merge(a, on="appointment_id", how="left")
    d["y"] = d["label"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    return d


def split(d):
    s = d["scheduled_start"]
    return (d[(s >= TRAIN_FROM) & (s < VALID_FROM)], d[(s >= VALID_FROM) & (s < TEST_FROM)], d[s >= TEST_FROM])


def feature_groups(cols):
    live = [c for c in cols if c.startswith(("wa48_", "call24_", "sms3_", "any_"))] + ["patient_asked_question"]
    history = [c for c in cols if c.startswith(("pt_", "pt_hist_"))]
    unit = [c for c in cols if c.startswith(("doc_", "unit_"))] + ["next_free_slot_days_at_booking", "seniority_level",
                                                                  "doctor_id", "is_overbooked_slot"]
    money = ["payment_mode", "fee_inr", "amount_prepaid_inr", "noshow_fee_policy", "noshow_fee_inr",
             "free_cancel_window_hours", "is_free_followup", "paid_before_now"]
    context = [c for c in cols if c.startswith(("ctx_", "clim_", "fc_"))]
    taken = set(live + history + unit + money + context) | set(META) | {"y"}
    booking = [c for c in cols if c not in taken]
    return dict(booking=booking, history=history, unit=unit, money=money, context=context, live=live)


# ---------------- metrics ----------------
def ece(y, p, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def evaluate(y, P, snap=None, thr=None):
    y = np.asarray(y)
    P = np.clip(np.asarray(P, float), 1e-7, 1)
    P = P / P.sum(1, keepdims=True)
    att = np.isin(y, ATTEND).astype(int)
    p_att = P[:, ATTEND].sum(1)
    ns = (y == 2).astype(int)
    wasted = np.isin(y, WASTED).astype(int)
    p_w = P[:, WASTED].sum(1)
    thr = 0.5 if thr is None else thr
    out = dict(
        n=int(len(y)),
        attend_rate=float(att.mean()),
        attend_auc=float(roc_auc_score(att, p_att)),
        not_attend_pr_auc=float(average_precision_score(1 - att, 1 - p_att)),
        attend_brier=float(brier_score_loss(att, p_att)),
        attend_ece=ece(att, p_att),
        attend_acc_at_0_5=float(((p_att >= 0.5) == att).mean()),
        attend_acc_best=float(((p_att >= thr) == att).mean()),
        majority_baseline_acc=float(max(att.mean(), 1 - att.mean())),
        noshow_auc=float(roc_auc_score(ns, P[:, 2])),
        noshow_pr_auc=float(average_precision_score(ns, P[:, 2])),
        noshow_brier=float(brier_score_loss(ns, P[:, 2])),
        wasted_auc=float(roc_auc_score(wasted, p_w)),
        multi_logloss=float(log_loss(y, P, labels=list(range(len(CLASSES))))),
        top1_acc=float((P.argmax(1) == y).mean()),
    )
    if snap is not None:
        per = {}
        for s in ["at_booking", "t_minus_72h", "t_minus_20h", "t_minus_2h", "random_time"]:
            m = np.asarray(snap) == s
            if m.sum() > 500:
                yy, pp = att[m], p_att[m]
                per[s] = dict(n=int(m.sum()), attend_auc=float(roc_auc_score(yy, pp)),
                              attend_acc=float(((pp >= thr) == yy).mean()),
                              majority_acc=float(max(yy.mean(), 1 - yy.mean())),
                              noshow_auc=float(roc_auc_score((y[m] == 2), P[m, 2])),
                              attend_ece=ece(yy, pp), top1_acc=float((P[m].argmax(1) == y[m]).mean()))
        out["by_snapshot"] = per
    return out


def best_threshold(y, P):
    att = np.isin(np.asarray(y), ATTEND).astype(int)
    p = np.asarray(P)[:, ATTEND].sum(1)
    grid = np.linspace(0.2, 0.8, 61)
    accs = [((p >= g) == att).mean() for g in grid]
    return float(grid[int(np.argmax(accs))])


# ---------------- calibration ----------------
def fit_temperature(logits, y):
    from scipy.optimize import minimize_scalar

    def nll(t):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
    return float(minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded").x)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------------- logging ----------------
LOG = REPORTS / "iterations.json"


def log_iteration(name, what, why, metrics, verdict, extra=None):
    REPORTS.mkdir(exist_ok=True)
    log = json.loads(LOG.read_text()) if LOG.exists() else []
    log = [r for r in log if r["name"] != name]
    log.append(dict(name=name, what=what, why=why, metrics=metrics, verdict=verdict, extra=extra or {},
                    logged_at=time.strftime("%Y-%m-%d %H:%M")))
    LOG.write_text(json.dumps(log, indent=1, default=float))


def short(m):
    keys = ["attend_auc", "attend_acc_best", "majority_baseline_acc", "noshow_auc", "noshow_pr_auc", "wasted_auc",
            "attend_brier", "attend_ece", "multi_logloss", "top1_acc"]
    return " | ".join(f"{k}={m[k]:.4f}" for k in keys if k in m)
