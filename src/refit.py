"""Production refit: same recipe as the tested model, trained on every month available."""
import gc, json, time
import joblib, lightgbm as lgb, pandas as pd
from config import MODELS, DATA
from modeling import load_snapshots
from train_final import VERSION, to_levels

t0 = time.time()
ev = joblib.load(MODELS / "eval_model.joblib")
feats, levels, p = ev["feats"], ev["cat_levels"], ev["params"]
d = load_snapshots()
d = d[d["scheduled_start"] >= pd.Timestamp("2024-08-01")]
X = to_levels(d[feats], levels); y = d["y"].values
lat = pd.read_parquet(DATA / "appointment_outcomes.parquet", columns=["appointment_id", "late_minutes"]).set_index("appointment_id")["late_minutes"]
late = d["appointment_id"].map(lat).values
meta = dict(start=str(d["scheduled_start"].min().date()), end=str(d["scheduled_start"].max().date()))
del d; gc.collect()
n_iter = int(ev["model"].best_iteration * 1.15)
prod = lgb.train(p, lgb.Dataset(X, y, free_raw_data=True), n_iter)
print("multiclass done", round(time.time() - t0), flush=True)
m = (y <= 1) & ~pd.isna(late)
qp = dict(objective="quantile", learning_rate=0.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.7,
          bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=2)
q50 = lgb.train(dict(qp, alpha=0.5), lgb.Dataset(X[m], late[m]), min(ev["late_q50"].best_iteration or 400, 800))
q90 = lgb.train(dict(qp, alpha=0.9), lgb.Dataset(X[m], late[m]), min(ev["late_q90"].best_iteration or 400, 800))
bundle = dict(ev, model=prod, late_q50=q50, late_q90=q90, version=VERSION, n_iter=n_iter,
              trained_on=f"{meta['start']} to {meta['end']}")
joblib.dump(bundle, MODELS / "champion.joblib")
reg = MODELS / "model_registry.json"
reg.write_text(json.dumps([dict(model_version=VERSION, trained_at=time.strftime("%Y-%m-%d %H:%M"), train_from=meta["start"],
    train_to=meta["end"], status="champion", metrics={k: ev["metrics"][k] for k in ["attend_auc", "noshow_auc", "wasted_auc",
    "attend_brier", "attend_ece", "multi_logloss", "attend_acc_best"]})], indent=1))
print("champion saved", n_iter, round(time.time() - t0), flush=True)
