"""Iteration 10: hyperparameter search with Optuna (time-ordered validation)."""
import json
import joblib
import lightgbm as lgb
import numpy as np
import optuna
from sklearn.metrics import log_loss

from config import MODELS, REPORTS, CLASSES
from experiments import BASE_PARAMS, sample_appts
from modeling import load_snapshots, split

optuna.logging.set_verbosity(optuna.logging.WARNING)
d = load_snapshots()
tr, va, te = split(d)
feats = joblib.load(MODELS / "step9.joblib")["feats"]
trs = sample_appts(tr, 0.2, seed=3)
vas = sample_appts(va, 0.6, seed=3)


def objective(trial):
    p = dict(BASE_PARAMS, learning_rate=0.06,
             num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
             min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 100, 2000, log=True),
             feature_fraction=trial.suggest_float("feature_fraction", 0.4, 0.95),
             bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 0.95),
             lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
             lambda_l2=trial.suggest_float("lambda_l2", 1e-2, 50, log=True),
             cat_l2=trial.suggest_float("cat_l2", 1, 50, log=True),
             cat_smooth=trial.suggest_float("cat_smooth", 5, 200, log=True),
             min_data_per_group=trial.suggest_int("min_data_per_group", 50, 1000, log=True),
             min_gain_to_split=trial.suggest_float("min_gain_to_split", 0, 1.0))
    dtr = lgb.Dataset(trs[feats], trs["y"], params={"feature_pre_filter": False})
    dva = lgb.Dataset(vas[feats], vas["y"], reference=dtr)
    m = lgb.train(p, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
    trial.set_user_attr("iters", m.best_iteration)
    return m.best_score["valid_0"]["multi_logloss"]


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=11))
study.enqueue_trial(dict(num_leaves=31, min_data_in_leaf=400, feature_fraction=0.7, bagging_fraction=0.8, lambda_l1=0.001,
                         lambda_l2=5.0, cat_l2=10, cat_smooth=50, min_data_per_group=200, min_gain_to_split=0.0))
study.optimize(objective, n_trials=14, timeout=2100, show_progress_bar=False,
               callbacks=[lambda s, t: print(f"trial {t.number:2d} logloss={t.value:.5f} best={s.best_value:.5f}", flush=True)])
res = dict(best_params=study.best_params, best_value=study.best_value, default_value=study.trials[0].value,
           trials=[dict(n=t.number, value=t.value, params=t.params) for t in study.trials])
(REPORTS / "optuna.json").write_text(json.dumps(res, indent=1))
print(res["best_params"], res["default_value"], res["best_value"])
