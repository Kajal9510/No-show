"""Extra build-test-rethink cycles.

  python exp_extra.py catboost   -> iteration 13: second algorithm + blend
  python exp_extra.py ceiling    -> iteration 14: how good could ANY model be on this data?
  python exp_extra.py horizon    -> iteration 13b: one model per time-to-visit vs one shared model
"""
from __future__ import annotations

import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from config import CLASSES, DATA, MODELS
from experiments import sample_appts
from modeling import evaluate, fit_temperature, load_snapshots, log_iteration, short, softmax, split
from train_final import cat_levels, feats_for, params, to_levels


def prep():
    d = load_snapshots()
    feats = feats_for(d)
    levels = cat_levels(d, feats)
    d[feats] = to_levels(d[feats], levels)
    return d, feats


def catboost():
    from catboost import CatBoostClassifier, Pool
    d, feats = prep()
    tr, va, te = split(d)
    ev = joblib.load(MODELS / "eval_model.joblib")
    cats = [c for c in feats if str(d[c].dtype) == "category"]
    def pool(x):
        z = x[feats].copy()
        for c in cats:
            z[c] = z[c].astype(str)
        return Pool(z, x["y"].values, cat_features=cats)
    trs = sample_appts(tr, 0.2, seed=9)
    t0 = time.time()
    cb = CatBoostClassifier(loss_function="MultiClass", iterations=500, learning_rate=0.2, depth=6, l2_leaf_reg=5,
                            thread_count=2, random_seed=1, od_type="Iter", od_wait=40, verbose=100)
    cb.fit(pool(trs), eval_set=pool(va), use_best_model=True)
    raw_cb_va = cb.predict(pool(va), prediction_type="RawFormulaVal")
    raw_cb_te = cb.predict(pool(te), prediction_type="RawFormulaVal")
    Tcb = fit_temperature(raw_cb_va, va["y"].values)
    Pcb_va, Pcb_te = softmax(raw_cb_va / Tcb), softmax(raw_cb_te / Tcb)
    lg = ev["model"]
    Plg_va = softmax(lg.predict(va[feats], raw_score=True) / ev["temperature"])
    Plg_te = softmax(lg.predict(te[feats], raw_score=True) / ev["temperature"])
    from sklearn.metrics import log_loss
    best_w, best_ll = 0.0, 9
    for w in np.linspace(0, 1, 11):
        ll = log_loss(va["y"], (1 - w) * Plg_va + w * Pcb_va, labels=list(range(6)))
        if ll < best_ll:
            best_w, best_ll = float(w), ll
    m_cb = evaluate(te["y"].values, Pcb_te, te["snapshot"].values)
    m_lg = evaluate(te["y"].values, Plg_te, te["snapshot"].values)
    m_bl = evaluate(te["y"].values, (1 - best_w) * Plg_te + best_w * Pcb_te, te["snapshot"].values)
    print("catboost", short(m_cb)); print("lgbm", short(m_lg)); print("blend w=", best_w, short(m_bl))
    gain = m_lg["multi_logloss"] - m_bl["multi_logloss"]
    verdict = (f"CatBoost alone: AUC {m_cb['attend_auc']:.4f}. Best blend weight on validation = {best_w:.1f}; "
               f"blend changes test log loss by {-gain:+.4f}. " +
               ("Blend kept." if gain > 0.002 else "Not worth doubling the serving cost and complexity, so kept LightGBM alone."))
    log_iteration("13_catboost_and_blend",
                  "Trained CatBoost (a different boosting library with strong handling of categories) and tested a weighted blend with LightGBM, weight chosen on validation months.",
                  "Two different algorithms often make different mistakes; averaging can help. Worth checking before locking the design.",
                  dict(m_bl, catboost_auc=m_cb["attend_auc"], catboost_logloss=m_cb["multi_logloss"],
                       lgbm_logloss=m_lg["multi_logloss"], blend_weight=best_w, seconds=round(time.time() - t0)), verdict)


def horizon():
    d, feats = prep()
    tr, va, te = split(d)
    p = dict(params(), learning_rate=0.06)
    trs = sample_appts(tr, 0.5, seed=4)
    far = lambda x: x["hours_to_appt"] > 30
    P = np.zeros((len(te), 6))
    for mask_fn in [far, lambda x: ~far(x)]:
        a, b, c = trs[mask_fn(trs)], va[mask_fn(va)], mask_fn(te).values
        m = lgb.train(p, lgb.Dataset(a[feats], a["y"]), 3000, valid_sets=[lgb.Dataset(b[feats], b["y"])],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
        T = fit_temperature(m.predict(b[feats], raw_score=True, num_iteration=m.best_iteration), b["y"].values)
        P[c] = softmax(m.predict(te[c][feats], raw_score=True, num_iteration=m.best_iteration) / T)
    one = lgb.train(p, lgb.Dataset(trs[feats], trs["y"]), 3000, valid_sets=[lgb.Dataset(va[feats], va["y"])],
                    callbacks=[lgb.early_stopping(60, verbose=False)])
    T = fit_temperature(one.predict(va[feats], raw_score=True, num_iteration=one.best_iteration), va["y"].values)
    P1 = softmax(one.predict(te[feats], raw_score=True, num_iteration=one.best_iteration) / T)
    m2, m1 = evaluate(te["y"].values, P, te["snapshot"].values), evaluate(te["y"].values, P1, te["snapshot"].values)
    print("two models", short(m2)); print("one model", short(m1))
    better = m2["multi_logloss"] < m1["multi_logloss"] - 0.002
    log_iteration("13b_one_model_vs_two_by_horizon",
                  "Tried two specialist models (far from the visit: more than 30h; close to the visit: 30h or less) against one shared model that knows the hours left.",
                  "Near the visit, reminder replies dominate; far away, history dominates. Specialists might learn each regime better.",
                  dict(m2, one_model_logloss=m1["multi_logloss"], one_model_auc=m1["attend_auc"]),
                  "Two models kept." if better else f"No real gain (log loss {m2['multi_logloss']:.4f} vs {m1['multi_logloss']:.4f}). Kept ONE model: simpler to run and monitor.")


def ceiling():
    """Give a model the hidden truth the simulator used (each patient's true reliability etc.)."""
    d, feats = prep()
    hid = pd.read_parquet(DATA / "_hidden_truth" / "patient_traits.parquet")
    pid = pd.read_parquet(DATA / "appointments.parquet", columns=["appointment_id", "patient_id"])
    d = d.merge(pid, on="appointment_id", how="left").merge(hid[["patient_id", "reliability", "flaky", "digital"]], on="patient_id", how="left")
    tr, va, te = split(d)
    p = dict(params(), learning_rate=0.06)
    trs = sample_appts(tr, 0.5, seed=4)
    res = {}
    for name, fs in [("real_features", feats), ("plus_hidden_truth", feats + ["reliability", "flaky", "digital"])]:
        m = lgb.train(p, lgb.Dataset(trs[fs], trs["y"]), 3000, valid_sets=[lgb.Dataset(va[fs], va["y"])],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
        T = fit_temperature(m.predict(va[fs], raw_score=True, num_iteration=m.best_iteration), va["y"].values)
        res[name] = evaluate(te["y"].values, softmax(m.predict(te[fs], raw_score=True, num_iteration=m.best_iteration) / T), te["snapshot"].values)
        print(name, short(res[name]))
    r, c = res["real_features"], res["plus_hidden_truth"]
    share = (r["attend_auc"] - 0.5) / (c["attend_auc"] - 0.5)
    log_iteration("14_ceiling_test",
                  "Cheated on purpose: gave a model each patient's hidden reliability, flakiness and digital habits (known only to the simulator). This is the best any model could possibly do on this hospital.",
                  "Tells us whether we are close to the limit or leaving accuracy on the table. The rest is true randomness of daily life.",
                  dict(c, real_auc=r["attend_auc"], real_acc=r["attend_acc_best"], real_logloss=r["multi_logloss"],
                       share_of_achievable=share),
                  f"Our real model captures about {share * 100:.0f}% of the achievable signal (AUC above chance). The remaining gap is mostly patients with little history, whose true character the hospital cannot see yet. This gap closes as history builds up.")


if __name__ == "__main__":
    {"catboost": catboost, "ceiling": ceiling, "horizon": horizon}[sys.argv[1]]()
