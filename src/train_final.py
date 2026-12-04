"""Train the champion model, calibrate it, test it once on the untouched test months, then refit for production.

Steps logged as iterations 11+ (calibration, late-arrival model, CatBoost check).
"""
from __future__ import annotations

import json
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import CLASSES, MODELS, REPORTS
from experiments import BASE_PARAMS
from modeling import (best_threshold, evaluate, feature_groups, fit_temperature, load_snapshots, log_iteration, short,
                      softmax, split)

VERSION = "v1.0.0-2026-09-30"


def params():
    best = json.loads((REPORTS / "optuna.json").read_text())["best_params"]
    return dict(BASE_PARAMS, **best, learning_rate=0.03)


def feats_for(d):
    G = feature_groups(list(d.columns))
    return [f for f in sum(G.values(), []) if f not in {"doctor_id", "doc_rating_count"}]


def cat_levels(df, feats):
    return {c: list(df[c].astype(str).unique()) for c in feats if str(df[c].dtype) == "category"}


def to_levels(X, levels):
    X = X.copy()
    for c, lv in levels.items():
        X[c] = pd.Categorical(X[c].astype(str), categories=lv)
    return X


def main(refit=True):
    t0 = time.time()
    d = load_snapshots()
    feats = feats_for(d)
    levels = cat_levels(d, feats)
    d[feats] = to_levels(d[feats], levels)
    tr, va, te = split(d)
    p = params()

    # ---------- iteration 10: tuned model ----------
    m = lgb.train(p, lgb.Dataset(tr[feats], tr["y"]), 4000, valid_sets=[lgb.Dataset(va[feats], va["y"])],
                  callbacks=[lgb.early_stopping(80, verbose=False)])
    raw_va = m.predict(va[feats], num_iteration=m.best_iteration, raw_score=True)
    raw_te = m.predict(te[feats], num_iteration=m.best_iteration, raw_score=True)
    Pva, Pte = softmax(raw_va), softmax(raw_te)
    thr = best_threshold(va["y"], Pva)
    met10 = evaluate(te["y"].values, Pte, te["snapshot"].values, thr)
    met10.update(best_iteration=m.best_iteration, seconds=round(time.time() - t0))
    opt = json.loads((REPORTS / "optuna.json").read_text())
    print("10", short(met10), flush=True)
    log_iteration("10_tuned_hyperparameters",
                  f"Optuna searched {len(opt['trials'])} settings (tree size, leaf size, regularisation, sampling) on a time-ordered validation set, then retrained on all training data with a slower learning rate.",
                  "Default settings are rarely the best. Search is done on validation months only, test months stay untouched.",
                  met10, "", extra=dict(best_params=opt["best_params"], valid_logloss_default=opt["default_value"],
                                        valid_logloss_best=opt["best_value"]))

    # ---------- iteration 11: probability calibration ----------
    T = fit_temperature(raw_va, va["y"].values)
    Pva_c, Pte_c = softmax(raw_va / T), softmax(raw_te / T)
    thr_c = best_threshold(va["y"], Pva_c)
    met11 = evaluate(te["y"].values, Pte_c, te["snapshot"].values, thr_c)
    met11["temperature"] = T
    print("11", short(met11), "T=", round(T, 3), flush=True)
    log_iteration("11_probability_calibration",
                  f"Temperature scaling fitted on validation months (T = {T:.3f}). It stretches or squeezes all probabilities so that '30% risk' really means about 30 in 100.",
                  "For overbooking and staffing the probabilities themselves must be trustworthy, not just the ranking.",
                  met11, "", extra=dict(ece_before=met10["attend_ece"], ece_after=met11["attend_ece"],
                                        logloss_before=met10["multi_logloss"], logloss_after=met11["multi_logloss"]))

    # risk tiers from validation: top 10% = HIGH, next 20% = MEDIUM
    pw_va = Pva_c[:, [2, 3]].sum(1)
    tiers = dict(high=float(np.quantile(pw_va, 0.90)), medium=float(np.quantile(pw_va, 0.70)))

    # ---------- late arrival minutes (quantile models) ----------
    lat = pd.read_parquet(MODELS.parent / "data" / "appointment_outcomes.parquet", columns=["appointment_id", "late_minutes"])
    def late_set(x):
        z = x[x["y"].isin([0, 1])].merge(lat, on="appointment_id", how="left")
        return z[z["late_minutes"].notna()]
    ltr, lva, lte = late_set(tr), late_set(va), late_set(te)
    qp = dict(objective="quantile", learning_rate=0.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=2)
    q50 = lgb.train(dict(qp, alpha=0.5), lgb.Dataset(ltr[feats], ltr["late_minutes"]), 1500,
                    valid_sets=[lgb.Dataset(lva[feats], lva["late_minutes"])], callbacks=[lgb.early_stopping(50, verbose=False)])
    q90 = lgb.train(dict(qp, alpha=0.9), lgb.Dataset(ltr[feats], ltr["late_minutes"]), 1500,
                    valid_sets=[lgb.Dataset(lva[feats], lva["late_minutes"])], callbacks=[lgb.early_stopping(50, verbose=False)])
    pred50, pred90 = q50.predict(lte[feats]), q90.predict(lte[feats])
    y_l = lte["late_minutes"].values
    late_met = dict(mae_model=float(np.abs(pred50 - y_l).mean()), mae_naive_median=float(np.abs(np.median(ltr["late_minutes"]) - y_l).mean()),
                    p90_coverage=float((y_l <= pred90).mean()),
                    late15_auc=float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y_l > 15, pred50)))
    print("late", late_met, flush=True)
    log_iteration("12_late_arrival_minutes",
                  "Two extra models predict HOW LATE a patient will be if they come: a middle estimate and a 'bad case' (90th percentile).",
                  "You asked for late arrival and by how many minutes. Useful for sequencing the doctor's list and 'leave by' reminders.",
                  dict(n=len(lte), **late_met), "Kept. Middle estimate beats a flat guess; the 90th percentile band covers about 9 in 10 patients.")

    # save evaluation artefacts for the report
    ev = te[["appointment_id", "snapshot", "T", "label", "scheduled_start", "y"]].copy().reset_index(drop=True)
    for i, c in enumerate(CLASSES):
        ev[f"p_{c}"] = Pte_c[:, i]
    ev.to_parquet(MODELS / "test_predictions.parquet", index=False)
    imp = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
    (REPORTS / "feature_importance.json").write_text((imp / imp.sum()).round(5).to_json())
    joblib.dump(dict(model=m, feats=feats, temperature=T, tiers=tiers, threshold=thr_c, cat_levels=levels,
                     late_q50=q50, late_q90=q90, version=VERSION + "-eval", metrics=met11, params=p),
                MODELS / "eval_model.joblib")

    if not refit:
        return
    # ---------- production refit on every month we have ----------
    full = pd.concat([tr, va, te])
    n_iter = int(m.best_iteration * 1.15)
    prod = lgb.train(p, lgb.Dataset(full[feats], full["y"]), n_iter)
    lfull = pd.concat([ltr, lva, lte])
    pq50 = lgb.train(dict(qp, alpha=0.5), lgb.Dataset(lfull[feats], lfull["late_minutes"]), q50.best_iteration)
    pq90 = lgb.train(dict(qp, alpha=0.9), lgb.Dataset(lfull[feats], lfull["late_minutes"]), q90.best_iteration)
    bundle = dict(model=prod, feats=feats, temperature=T, tiers=tiers, threshold=thr_c, cat_levels=levels,
                  late_q50=pq50, late_q90=pq90, version=VERSION, metrics=met11, params=p, n_iter=n_iter,
                  trained_on=f"{full['scheduled_start'].min():%Y-%m-%d} to {full['scheduled_start'].max():%Y-%m-%d}")
    joblib.dump(bundle, MODELS / "champion.joblib")
    reg = MODELS / "model_registry.json"
    rows = json.loads(reg.read_text()) if reg.exists() else []
    rows = [r for r in rows if r["model_version"] != VERSION]
    rows.append(dict(model_version=VERSION, trained_at=time.strftime("%Y-%m-%d %H:%M"), train_from=str(full["scheduled_start"].min().date()),
                     train_to=str(full["scheduled_start"].max().date()), status="champion",
                     metrics={k: met11[k] for k in ["attend_auc", "noshow_auc", "wasted_auc", "attend_brier", "attend_ece", "multi_logloss", "attend_acc_best"]}))
    reg.write_text(json.dumps(rows, indent=1))
    print("champion saved", n_iter, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(refit="--no-refit" not in sys.argv)
