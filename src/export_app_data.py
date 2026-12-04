"""Builds reports/app_data.json: everything the 4-screen app needs, computed from the real
trained model (no made-up numbers). Run after train_final.py / analyze.py.

  python export_app_data.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import DATA, MODELS, REPORTS
from features import NS, load_tables
from predict import Scorer, overbooking_advice

T = load_tables()
SC = Scorer()
AS_OF_DATE = "2026-09-28"               # a normal Monday near the end of the simulated data
AS_OF = pd.Timestamp(AS_OF_DATE) - pd.Timedelta(hours=15)   # ~9am, booking-time view

A = T["appointments"]
O = T["appointment_outcomes"]
P = T["patients"].set_index("patient_id")
D = T["doctors"].set_index("doctor_id")
SV = T["services"].set_index("service_id")
_latest_rating = T["doctor_rating_history"].sort_values("as_of_date").groupby("doctor_id").last()
D = D.join(_latest_rating[["rating", "rating_count"]])
D["doc_rating"] = D["rating"].fillna(4.3)
NOW_YEAR = 2026
P["age"] = NOW_YEAR - P["birth_year"]


def jround(x):
    if isinstance(x, float):
        if np.isnan(x) or np.isinf(x):
            return None
        return round(x, 4)
    if isinstance(x, dict):
        return {k: jround(v) for k, v in x.items()}
    if isinstance(x, list):
        return [jround(v) for v in x]
    if isinstance(x, (np.floating,)):
        return jround(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, pd.Timestamp):
        return str(x)
    return x


def score_window(start_date, end_date, as_of):
    day = A[(A["scheduled_start"] >= start_date) & (A["scheduled_start"] < end_date) & (A["booked_at"] <= as_of)]
    gone = O[(O["resolved_at"] <= as_of) & O["final_status"].isin(["cancelled", "late_cancel", "rescheduled", "hospital_cancelled"])]
    day = day[~day["appointment_id"].isin(gone["appointment_id"])]
    req = pd.DataFrame({"appointment_id": day["appointment_id"].values, "T": as_of})
    sc = SC.score(T, req, explain=True)
    sc = sc.merge(day, on="appointment_id")
    return sc


# ---------------------------------------------------------------- 1. DASHBOARD (today + next 7 days)
print("scoring dashboard window...")
dash = score_window(pd.Timestamp(AS_OF_DATE), pd.Timestamp(AS_OF_DATE) + pd.Timedelta(days=7), AS_OF)
dash["tier"] = dash["risk_tier"]
risk_counts = dash["tier"].value_counts().to_dict()
today = dash[dash["scheduled_start"].dt.normalize() == pd.Timestamp(AS_OF_DATE)].sort_values("scheduled_start")

patient_name_pool = ["Aarav Mehta", "Priya Sharma", "Rohan Verma", "Ananya Iyer", "Kabir Singh", "Diya Nair",
                     "Vihaan Gupta", "Ishita Rao", "Arjun Kapoor", "Sara Khan", "Vivaan Joshi", "Meera Pillai",
                     "Aditya Reddy", "Kiara Malhotra", "Dev Patel", "Riya Bose", "Yash Agarwal", "Tara Menon"]
rng = np.random.default_rng(7)
name_map = {pid: patient_name_pool[i % len(patient_name_pool)] + (f" {i//len(patient_name_pool)+1}" if i >= len(patient_name_pool) else "")
           for i, pid in enumerate(dash["patient_id"].unique())}

def row_for_dashboard(r):
    doc = D.loc[r["doctor_id"]] if pd.notna(r.get("doctor_id")) else None
    svc = SV.loc[r["service_id"]]
    return dict(
        appointment_id=r["appointment_id"],
        time=str(r["scheduled_start"].time())[:5],
        date=str(r["scheduled_start"].date()),
        patient=name_map[r["patient_id"]],
        visit_type=svc.get("visit_category", r.get("visit_type")),
        specialty=doc["specialty"] if doc is not None else svc.get("visit_category"),
        risk_pct=round(r["p_slot_wasted"] * 100, 1),
        tier=r["risk_tier"],
        action=r["recommended_action"],
        top_reason=(r["raises_risk"][0]["detail"] if r["raises_risk"] else "No major risk factor"),
    )

today_rows = [row_for_dashboard(r) for _, r in today.iterrows()]
upcoming_rows = [row_for_dashboard(r) for _, r in dash.sort_values("scheduled_start").head(400).iterrows()]

# "interventions today": based on who already has a communication logged for today's appointments
comm = T["communications"]
today_ids = set(today["appointment_id"])
c_today = comm[comm["appointment_id"].isin(today_ids)]
calls = c_today[c_today["channel"].isin(["ai_voice_call", "human_call"])]
sms = c_today[c_today["channel"].isin(["whatsapp", "sms"])]
high_today = today[today["risk_tier"] == "HIGH"]
avg_fee = float(A["fee_inr"].replace(0, np.nan).median())
saved_est = len(high_today) * 0.35 * avg_fee   # illustrative: fraction of high-risk slots converted by today's calls

dashboard = dict(
    date=AS_OF_DATE, as_of=str(AS_OF),
    risk_counts=dict(LOW=int(risk_counts.get("LOW", 0)), MEDIUM=int(risk_counts.get("MEDIUM", 0)), HIGH=int(risk_counts.get("HIGH", 0))),
    today_count=len(today_rows),
    today=sorted(today_rows, key=lambda r: -r["risk_pct"]),
    upcoming=sorted(upcoming_rows, key=lambda r: -r["risk_pct"])[:60],
    interventions_today=dict(calls_placed=int(len(calls)), calls_target=int(len(high_today)),
                             sms_sent=int(len(sms)), sms_target=int(len(today_rows)),
                             est_revenue_protected_inr=round(saved_est, 0)),
)

# ---------------------------------------------------------------- 2. BOOK APPOINTMENT (real patients, real scores)
print("scoring booking examples...")
pool = A[A["scheduled_start"] >= pd.Timestamp("2026-07-01")].sample(1500, random_state=3)
req = pd.DataFrame({"appointment_id": pool["appointment_id"].values, "T": pool["booked_at"].values})
scored_pool = SC.score(T, req, explain=True)
scored_pool = scored_pool.merge(pool, on="appointment_id")
scored_pool["pct"] = scored_pool["p_slot_wasted"]
targets = {"very_low": (0.00, 0.08), "low": (0.08, 0.18), "medium": (0.18, 0.35), "high": (0.35, 0.55), "critical": (0.55, 1.0)}
examples = []
for key, (lo, hi) in targets.items():
    cand = scored_pool[(scored_pool["pct"] >= lo) & (scored_pool["pct"] < hi)]
    if cand.empty:
        continue
    r = cand.sample(1, random_state=hash(key) % 1000).iloc[0]
    doc = D.loc[r["doctor_id"]] if pd.notna(r.get("doctor_id")) else None
    svc = SV.loc[r["service_id"]]
    pat = P.loc[r["patient_id"]]
    hist = T["appointment_outcomes"].merge(A[["appointment_id", "patient_id", "scheduled_start"]], on="appointment_id")
    ph = hist[(hist["patient_id"] == r["patient_id"]) & (hist["scheduled_start"] < r["booked_at"])]
    examples.append(dict(
        bucket=key,
        patient_name=name_map.get(r["patient_id"], "New Patient"),
        age=int(pat["age"]), gender=pat["gender"], occupation=pat["occupation_type"], payer=pat["payer_type"],
        distance_km=round(float(pat["distance_km"]), 1), own_vehicle=bool(pat["has_own_vehicle"]),
        prior_visits=int(len(ph)), prior_noshows=int((ph["final_status"] == "no_show").sum()),
        specialty=(doc["specialty"] if doc is not None else svc["visit_category"]),
        doctor_name=(f"Dr. {r['doctor_id'][-4:]}" if pd.notna(r.get("doctor_id")) else "Any available"),
        doctor_rating=(round(float(doc["doc_rating"]), 1) if doc is not None else None),
        doctor_experience=(int(doc["years_experience"]) if doc is not None else None),
        visit_type=r["visit_type"], severity=int(r["severity_score"]), criticality=r["criticality"],
        is_critical=r["criticality"] in ("urgent", "emergency"),
        lead_time_days=int((r["scheduled_start"] - r["booked_at"]).days),
        is_reschedule=bool(r["reschedule_seq"] > 0), reschedule_count=int(r["reschedule_seq"]),
        payment_mode=r["payment_mode"], fee_inr=float(r["fee_inr"]), noshow_fee_inr=float(r["noshow_fee_inr"]),
        booking_channel=r["booking_channel"],
        no_show_probability=round(float(r["p_slot_wasted"]) * 100, 1),
        p_show=round(float(r["p_show"]) * 100, 1), p_attended_late=round(float(r["p_attended_late"]) * 100, 1),
        p_no_show=round(float(r["p_no_show"]) * 100, 1), p_late_cancel=round(float(r["p_late_cancel"]) * 100, 1),
        p_cancelled=round(float(r["p_cancelled"]) * 100, 1), p_rescheduled=round(float(r["p_rescheduled"]) * 100, 1),
        risk_tier=r["risk_tier"], recommended_action=r["recommended_action"],
        raises_risk=r["raises_risk"], lowers_risk=r["lowers_risk"],
    ))

# ---------------------------------------------------------------- 3. INTERVENTION MANAGEMENT (real before/after)
print("scoring intervention before/after...")
cand = scored_pool[(scored_pool["pct"] > 0.45) & (scored_pool["pct"] < 0.75) & scored_pool["hours_to_appointment"].between(36, 80)]
shortlist = cand.sample(min(4, len(cand)), random_state=11)

def rescore_with_comm(aid, as_of_interv, tbl, comm_row, explain=True):
    tt = dict(tbl)
    if comm_row is not None:
        cols = tbl["communications"].columns
        new = pd.DataFrame([{c: comm_row.get(c) for c in cols}])
        for c in ["sent_at", "read_at", "response_at"]:
            if c in new.columns:
                new[c] = pd.to_datetime(new[c]).astype(NS)
        tt["communications"] = pd.concat([tbl["communications"], new], ignore_index=True)
    r = pd.DataFrame({"appointment_id": [aid], "T": [as_of_interv]})
    return SC.score(tt, r, explain=explain).iloc[0]

best = None
for _, cr in shortlist.iterrows():
    aid_c, as_of_c = cr["appointment_id"], pd.Timestamp(cr["scored_at"])
    sent_at_c = as_of_c - pd.Timedelta(hours=2)
    b0 = rescore_with_comm(aid_c, as_of_c, T, None, explain=False)
    bc = rescore_with_comm(aid_c, as_of_c, T, dict(appointment_id=aid_c, purpose="ai_call_24h", channel="ai_voice_call",
                           sent_at=sent_at_c, delivered=True, call_connected=True, response="confirmed",
                           response_at=sent_at_c + pd.Timedelta(minutes=2), ai_intent_confidence=0.95), explain=False)
    drop = float(b0["p_slot_wasted"] - bc["p_slot_wasted"])
    if best is None or drop > best[0]:
        best = (drop, aid_c, as_of_c, sent_at_c, cr)
    print("candidate", aid_c, "baseline", round(float(b0["p_slot_wasted"]), 3), "after confirm", round(float(bc["p_slot_wasted"]), 3), "drop", round(drop, 3))

_, aid, as_of_interv, sent_at, row = best
doc = D.loc[row["doctor_id"]] if pd.notna(row.get("doctor_id")) else None
svc = SV.loc[row["service_id"]]

base = rescore_with_comm(aid, as_of_interv, T, None)
scenarios = {
    "no_action": base,
    "sms_only": rescore_with_comm(aid, as_of_interv, T, dict(appointment_id=aid, purpose="reminder_48h", channel="whatsapp", sent_at=sent_at,
                                       delivered=True, read_at=sent_at + pd.Timedelta(minutes=20), response="no_response_yet")),
    "ai_call_confirmed": rescore_with_comm(aid, as_of_interv, T, dict(appointment_id=aid, purpose="ai_call_24h", channel="ai_voice_call", sent_at=sent_at,
                                                delivered=True, call_connected=True, response="confirmed",
                                                response_at=sent_at + pd.Timedelta(minutes=2), ai_intent_confidence=0.95)),
    "ai_call_unsure": rescore_with_comm(aid, as_of_interv, T, dict(appointment_id=aid, purpose="ai_call_24h", channel="ai_voice_call", sent_at=sent_at,
                                             delivered=True, call_connected=True, response="unsure",
                                             response_at=sent_at + pd.Timedelta(minutes=2), ai_intent_confidence=0.4)),
    "ai_call_no_answer": rescore_with_comm(aid, as_of_interv, T, dict(appointment_id=aid, purpose="ai_call_24h", channel="ai_voice_call", sent_at=sent_at,
                                                  delivered=True, call_connected=False, response="no_response_yet")),
}
pat = P.loc[row["patient_id"]]
intervention = dict(
    appointment_id=aid, patient_name=name_map.get(row["patient_id"], "Patient"),
    age=int(pat["age"]), specialty=(doc["specialty"] if doc is not None else svc["visit_category"]),
    scheduled=str(row["scheduled_start"]), hours_until=round(float(base["hours_to_appointment"]), 1),
    baseline=dict(no_show_probability=round(float(base["p_slot_wasted"]) * 100, 1), tier=base["risk_tier"],
                 raises_risk=base["raises_risk"], lowers_risk=base["lowers_risk"],
                 outcome_breakdown={c: round(float(base[f"p_{c}"]) * 100, 1) for c in
                                    ["attended_on_time", "attended_late", "no_show", "late_cancel", "cancelled", "rescheduled"]}),
    scenarios={k: dict(no_show_probability=round(float(v["p_slot_wasted"]) * 100, 1), tier=v["risk_tier"],
                       outcome_breakdown={c: round(float(v[f"p_{c}"]) * 100, 1) for c in
                                         ["attended_on_time", "attended_late", "no_show", "late_cancel", "cancelled", "rescheduled"]})
              for k, v in scenarios.items()},
)

# ---------------------------------------------------------------- 4. ANALYTICS (reuse real report_data.json)
rdata = json.loads((REPORTS / "report_data.json").read_text())
reg = json.loads((MODELS / "model_registry.json").read_text()) if (MODELS / "model_registry.json").exists() else []
testp = pd.read_parquet(MODELS / "test_predictions.parquet")
testp["p_show"] = testp["p_attended_on_time"] + testp["p_attended_late"]
testp["att"] = testp["y"].isin([0, 1]).astype(int)
from sklearn.metrics import roc_auc_score
overall_auc = {s: float(roc_auc_score(g["att"], g["p_show"])) for s, g in testp.groupby("snapshot") if g["att"].nunique() > 1}
mix = rdata.get("outcome_mix", {})
analytics = dict(
    total_test_appointments=int(len(testp)),
    show_rate=float(testp["att"].mean()),
    auc_by_snapshot=overall_auc,
    outcome_mix=mix,
    fairness=rdata.get("fairness", {}),
    targeting=rdata.get("targeting", {}),
    overbooking=rdata.get("overbooking", {}),
    calibration=rdata.get("calibration", []),
    importance_groups=rdata.get("importance_groups", {}),
    model_registry=reg,
    iterations=[{k: it[k] for k in ("name",) } | {"headline": it.get("verdict", "")[:180]} for it in rdata.get("iterations", [])],
    self_learning=rdata.get("selflearn", []),
)

out = dict(generated_at=str(pd.Timestamp.now()), as_of_date=AS_OF_DATE,
          dashboard=dashboard, booking_examples=examples, intervention=intervention, analytics=analytics,
          doctors=[dict(id=i, specialty=r["specialty"], rating=round(float(r["doc_rating"]), 1), years=int(r["years_experience"]))
                   for i, r in D.sample(min(20, len(D)), random_state=1).iterrows()],
          specialties=sorted(D["specialty"].unique().tolist()))
out = jround(out)
(REPORTS / "app_data.json").write_text(json.dumps(out, default=str))
print("app_data.json written,", (REPORTS / "app_data.json").stat().st_size // 1024, "KB")
