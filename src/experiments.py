"""Build - test - analyse - rework loop. Run: python experiments.py <step>

Every step logs what was tried, why, the test metrics and the decision to
reports/iterations.json.
"""
from __future__ import annotations

import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import CLASSES, MODELS
from modeling import (best_threshold, evaluate, feature_groups, fit_temperature, load_snapshots, log_iteration,
                      short, softmax, split)

MODELS.mkdir(exist_ok=True)
BASE_PARAMS = dict(objective="multiclass", num_class=len(CLASSES), learning_rate=0.08, num_leaves=63,
                   min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                   lambda_l2=1.0, max_cat_to_onehot=8, cat_smooth=20, verbose=-1, num_threads=2, seed=1)


def sample_appts(df, frac, seed=0):
    ids = df["appointment_id"].unique()
    keep = np.random.default_rng(seed).choice(ids, int(len(ids) * frac), replace=False)
    return df[df["appointment_id"].isin(set(keep))]


def train_lgb(tr, va, feats, params=None, rounds=3000, weight=None):
    p = dict(BASE_PARAMS, **(params or {}))
    dtr = lgb.Dataset(tr[feats], tr["y"], weight=weight, free_raw_data=False)
    dva = lgb.Dataset(va[feats], va["y"], reference=dtr)
    m = lgb.train(p, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)])
    return m


def run_lgb_step(name, what, why, feats, tr, va, te, params=None, verdict="", weight=None):
    t0 = time.time()
    m = train_lgb(tr, va, feats, params, weight=weight)
    Pva = m.predict(va[feats], num_iteration=m.best_iteration)
    thr = best_threshold(va["y"], Pva)
    Pte = m.predict(te[feats], num_iteration=m.best_iteration)
    met = evaluate(te["y"].values, Pte, te["snapshot"].values, thr)
    met.update(best_iteration=m.best_iteration, n_features=len(feats), train_rows=len(tr), seconds=round(time.time() - t0))
    print(name, short(met), f"iters={m.best_iteration} {met['seconds']}s", flush=True)
    log_iteration(name, what, why, met, verdict)
    return m, met, Pva, Pte


def main(step):
    d = load_snapshots()
    tr, va, te = split(d)
    G = feature_groups([c for c in d.columns])
    print({k: len(v) for k, v in G.items()}, "train/valid/test rows", len(tr), len(va), len(te), flush=True)
    trs = sample_appts(tr, 0.5)

    if step == "1":
        # Iteration 1: naive baselines
        prior = np.bincount(tr["y"], minlength=len(CLASSES)) / len(tr)
        P = np.tile(prior, (len(te), 1))
        met = evaluate(te["y"].values, P, te["snapshot"].values, 0.5)
        print("prior", short(met))
        log_iteration("01_baseline_everyone_comes",
                      "Predict the average mix of outcomes for every appointment (no model).",
                      "Sets the floor. With about 72% attendance, saying 'everyone comes' is already ~72% accurate, which is why accuracy alone is misleading.",
                      met, "Floor to beat. Accuracy looks decent but the model cannot tell anyone apart (AUC 0.5).")

    if step == "2":
        # Iteration 2: classic logistic regression (what most papers start with)
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        num = ["lead_days", "age", "slot_hour", "hours_to_appt", "distance_km", "pt_noshow_rate_smooth", "pt_prior_appts",
               "severity_score", "fee_inr"]
        cat = ["visit_category", "slot_dow", "payer_type", "gender", "booking_channel", "visit_type", "criticality"]
        def prep(x):
            x = x[num + cat].copy()
            x[num] = x[num].fillna(0)
            x["lead_days"] = np.log1p(x["lead_days"].clip(0))
            x["hours_to_appt"] = np.log1p(x["hours_to_appt"].clip(0))
            for c in cat:
                x[c] = x[c].astype(str)
            return x
        ct = ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat)])
        lr = make_pipeline(ct, LogisticRegression(max_iter=400, C=1.0))
        s = sample_appts(tr, 0.35)
        lr.fit(prep(s), s["y"])
        thr = best_threshold(va["y"], lr.predict_proba(prep(va)))
        P = lr.predict_proba(prep(te))
        met = evaluate(te["y"].values, P, te["snapshot"].values, thr)
        print("logreg", short(met))
        log_iteration("02_logistic_regression_16_features",
                      "Multinomial logistic regression on 16 classic features (lead time, age, weekday, hour, visit type, past no-show rate, payer...).",
                      "The standard model in most published no-show studies. Simple and explainable.",
                      met, "Clear jump over the floor. Past behaviour and lead time carry most of it, matching the literature. Straight lines cannot capture interactions, so try trees next.")

    if step == "3":
        feats = G["booking"]
        run_lgb_step("03_gbm_booking_only", "LightGBM (gradient boosted trees) using only what is on the booking form: visit type, specialty, lead time, slot, channel, age, distance, payer, clinical severity.",
                     "Trees capture interactions (for example long lead time hurts far more for a routine dermatology visit than for chemo).",
                     feats, trs, va, te, verdict="Better than logistic regression even without patient history.")

    if step == "4":
        feats = G["booking"] + G["history"]
        run_lgb_step("04_plus_patient_history", "Added 30 patient-history features: past no-shows, cancels, reschedules, late arrivals, days since last visit, last waiting time, visits with this doctor, other active bookings.",
                     "Every study finds past behaviour is the strongest predictor.",
                     feats, trs, va, te, verdict="Biggest single gain so far, as expected.")

    if step == "5":
        feats = G["booking"] + G["history"] + G["unit"] + G["money"]
        run_lgb_step("05_plus_doctor_capacity_money", "Added doctor rating, experience, rolling 90-day no-show rate and waiting time of the doctor, next free slot (how easy to rebook), prepaid amount, no-show fee policy, free follow-up.",
                     "You asked about doctor, rating, availability, payment and fees. These matter in the literature too.",
                     feats, trs, va, te, verdict="Solid gain. Prepayment and ease-of-rebooking show up high in importance.")

    if step == "6":
        feats = G["booking"] + G["history"] + G["unit"] + G["money"] + G["context"]
        run_lgb_step("06_plus_weather_festivals", "Added calendar and weather: festivals within days, long weekends, wedding season, exam season, monthly climate, and 0 to 5 day weather and AQI forecasts.",
                     "Weather and holidays are known to shift attendance (Boston Children's study found weather improved accuracy).",
                     feats, trs, va, te, verdict="Small but real gain, mostly for near-term scores when forecasts exist.")

    if step == "7":
        feats = sum(G.values(), [])
        m, met, Pva, Pte = run_lgb_step("07_plus_live_engagement", "Added live signals: WhatsApp reminder delivered / read / replied, AI call connected / confirmed / unsure / cancel intent, AI confidence, patient questions, payment made after booking.",
                                        "Real-time scoring: the probability should update as the patient responds (or stays silent).",
                                        feats, trs, va, te, verdict="Large gain for scores 20h and 2h before the visit. This is the full feature set.")
        joblib.dump(dict(model=m, feats=feats), MODELS / "step7.joblib")


if __name__ == "__main__" and sys.argv[1] in list("1234567"):
    for s in sys.argv[1:]:
        main(s)


def step8():
    d = load_snapshots()
    tr, va, te = split(d)
    G = feature_groups(list(d.columns))
    trs = sample_appts(tr, 0.5)
    feats = [f for f in sum(G.values(), []) if f not in ("doctor_id",)]
    params = dict(learning_rate=0.03, min_data_in_leaf=400, cat_l2=10, cat_smooth=50, min_data_per_group=200,
                  lambda_l2=5.0, num_leaves=31, feature_fraction=0.7)
    m, met, _, _ = run_lgb_step(
        "08_fix_overfitting",
        "Diagnosed early stopping after only ~45 trees: the model was memorising individual doctor IDs (top feature by gain). Removed doctor_id as a raw category (doctor effects stay via rating, experience, rolling no-show rate, waiting time), smaller trees, stronger regularisation, slower learning rate.",
        "A model that memorises IDs looks fine in training but breaks when doctors join or leave. Production models must generalise.",
        feats, trs, va, te, params=params,
        verdict="")
    joblib.dump(dict(model=m, feats=feats, params=params), MODELS / "step8.joblib")


if __name__ == "__main__" and sys.argv[1:] == ["8"]:
    step8()


def step9():
    d = load_snapshots()
    tr, va, te = split(d)
    G = feature_groups(list(d.columns))
    drop = {"doctor_id", "doc_rating_count"}
    feats = [f for f in sum(G.values(), []) if f not in drop]
    params = dict(learning_rate=0.03, min_data_in_leaf=400, cat_l2=10, cat_smooth=50, min_data_per_group=200,
                  lambda_l2=5.0, num_leaves=31, feature_fraction=0.7)
    m, met, Pva, Pte = run_lgb_step(
        "09_full_data_drop_time_proxies",
        "Adversarial validation (a model trying to tell train rows from test rows) flagged doctor rating_count as a hidden clock: it only ever grows, so the model can use it to guess the date. Dropped it and trained on 100% of training appointments instead of 50%.",
        "Features that secretly encode time make a model decay after launch. More data reduces noise.",
        feats, tr, va, te, params=params, verdict="")
    joblib.dump(dict(model=m, feats=feats, params=params), MODELS / "step9.joblib")
    np.save(MODELS / "step9_Pva.npy", Pva)
    np.save(MODELS / "step9_Pte.npy", Pte)


if __name__ == "__main__" and sys.argv[1:] == ["9"]:
    step9()
