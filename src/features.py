"""One feature pipeline for training AND live scoring.

Every feature is computed "as of" a moment T. Only facts with a timestamp
before T are used, so the model never sees the future. The same function is
called by training (T = several snapshot times per appointment) and by the
API (T = now).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import BIG_FESTIVALS, DATA

NS = "datetime64[ns]"
# Long-term monthly normals for Gurugram (index = month number), like IMD climate normals
CLIMATE_NORMALS = {
    "rain_mm": np.array([0, 0.6, 0.6, 0.5, 0.3, 0.9, 3.0, 9.5, 10.0, 4.8, 0.5, 0.2, 0.3]),
    "max_temp_c": np.array([0, 20, 24, 30, 36, 40.5, 39.5, 35, 33, 33, 32, 27, 22]),
    "aqi": np.array([0, 330, 250, 190, 200, 210, 160, 85, 75, 105, 265, 400, 345]),
}
DAY = pd.Timedelta(days=1)


def load_tables(path=DATA):
    names = ["patients", "doctors", "services", "appointments", "appointment_outcomes", "communications",
             "appointment_events", "payments", "context_daily", "weather_forecasts", "doctor_rating_history"]
    t = {n: pd.read_parquet(path / f"{n}.parquet") for n in names}
    for df in t.values():
        for c in df.columns:
            if str(df[c].dtype).startswith("datetime64"):
                df[c] = df[c].astype(NS)
    return t


def _asof(left, right, on_left, on_right, by, cols, suffix="", allow_exact=False):
    """merge_asof that keeps the original row order of `left`."""
    l = left[[by, on_left]].copy()
    l["_i"] = np.arange(len(l))
    l = l.sort_values(on_left, kind="stable")
    # stable sort keeps the order the running totals were computed in, so ties resolve the same way every time
    r = right[[by, on_right] + cols].sort_values(on_right, kind="stable")
    m = pd.merge_asof(l, r, left_on=on_left, right_on=on_right, by=by, allow_exact_matches=allow_exact, direction="backward")
    m = m.sort_values("_i")
    out = m[cols].reset_index(drop=True)
    if suffix:
        out.columns = [c + suffix for c in cols]
    return out


def truncate_tables(t, C):
    """What the hospital database looked like at moment C. Used for the leakage test and back-tests."""
    C = pd.Timestamp(C)
    u = dict(t)
    u["appointments"] = t["appointments"][t["appointments"]["booked_at"] <= C]
    o = t["appointment_outcomes"]
    u["appointment_outcomes"] = o[(o["resolved_at"] <= C) & o["appointment_id"].isin(u["appointments"]["appointment_id"])]
    c = t["communications"][t["communications"]["sent_at"] <= C].copy()
    c.loc[c["read_at"] > C, "read_at"] = pd.NaT
    late = c["response_at"] > C
    c.loc[late, "response"] = "no_response"
    c.loc[late, ["response_at"]] = pd.NaT
    c.loc[late, "ai_detected_intent"] = None
    c.loc[late, "ai_intent_confidence"] = np.nan
    unknown_call = c["sent_at"] + pd.Timedelta(minutes=5) > C
    c["call_connected"] = c["call_connected"].astype(object)
    c.loc[unknown_call, "call_connected"] = None
    u["communications"] = c
    u["appointment_events"] = t["appointment_events"][t["appointment_events"]["event_ts"] <= C]
    u["payments"] = t["payments"][t["payments"]["payment_ts"] <= C]
    u["weather_forecasts"] = t["weather_forecasts"][t["weather_forecasts"]["issued_on"] <= C.normalize()]
    u["doctor_rating_history"] = t["doctor_rating_history"][t["doctor_rating_history"]["as_of_date"] <= C]
    u["patients"] = t["patients"]
    return u


# --------------------------------------------------------------------------
def make_snapshots(t, seed=7):
    """Training rows: each appointment scored at booking, 72h, 20h, 2h before, and one random moment."""
    rng = np.random.default_rng(seed)
    a = t["appointments"][["appointment_id", "booked_at", "scheduled_start"]].merge(
        t["appointment_outcomes"][["appointment_id", "final_status", "resolved_at", "cancel_ts", "reschedule_request_ts"]],
        on="appointment_id")
    a = a[a["final_status"] != "hospital_cancelled"].copy()
    gone = a["cancel_ts"].fillna(a["reschedule_request_ts"])  # when the slot stopped being active
    snaps = []
    for name, ts in [("at_booking", a["booked_at"] + pd.Timedelta(minutes=1)),
                     ("t_minus_72h", a["scheduled_start"] - pd.Timedelta(hours=72)),
                     ("t_minus_20h", a["scheduled_start"] - pd.Timedelta(hours=20)),
                     ("t_minus_2h", a["scheduled_start"] - pd.Timedelta(hours=2)),
                     ("random_time", a["booked_at"] + (a["scheduled_start"] - a["booked_at"] - pd.Timedelta(minutes=30)) * rng.random(len(a)))]:
        s = pd.DataFrame({"appointment_id": a["appointment_id"].values, "snapshot": name, "T": ts.values,
                          "label": a["final_status"].values, "gone": gone.values,
                          "booked_at": a["booked_at"].values, "scheduled_start": a["scheduled_start"].values})
        ok = (s["T"] >= s["booked_at"]) & (s["T"] < s["scheduled_start"]) & (s["gone"].isna() | (s["T"] < s["gone"]))
        if name == "t_minus_72h":
            ok &= (s["scheduled_start"] - s["booked_at"]) > pd.Timedelta(hours=80)
        if name == "t_minus_20h":
            ok &= (s["scheduled_start"] - s["booked_at"]) > pd.Timedelta(hours=26)
        if name == "t_minus_2h":
            ok &= (s["scheduled_start"] - s["booked_at"]) > pd.Timedelta(hours=4)
        snaps.append(s[ok])
    out = pd.concat(snaps, ignore_index=True)
    out["T"] = out["T"].astype(NS)
    return out[["appointment_id", "snapshot", "T", "label"]]


# --------------------------------------------------------------------------
def _patient_history(t, req):
    """Past behaviour of the patient, using only outcomes known before T."""
    a = t["appointments"][["appointment_id", "patient_id", "doctor_id", "service_id"]]
    o = t["appointment_outcomes"][["appointment_id", "final_status", "resolved_at", "late_minutes", "wait_minutes"]]
    h = a.merge(o, on="appointment_id")
    h = h[h["final_status"] != "hospital_cancelled"].copy()
    # an outcome is only "history" once the slot time has passed (stops a patient's own early check-in leaking in)
    sched = t["appointments"].set_index("appointment_id")["scheduled_start"].reindex(h["appointment_id"]).values
    h["resolved_at"] = np.maximum(h["resolved_at"].values, np.where(h["final_status"].str.startswith("attended"), sched, h["resolved_at"].values))
    h = h.sort_values("resolved_at", kind="stable")
    fs = h["final_status"]
    h["is_ns"] = (fs == "no_show").astype(int)
    h["is_att"] = fs.str.startswith("attended").astype(int)
    h["is_late"] = (fs == "attended_late").astype(int)
    h["is_cx"] = (fs == "cancelled").astype(int)
    h["is_lcx"] = (fs == "late_cancel").astype(int)
    h["is_rs"] = (fs == "rescheduled").astype(int)
    h["one"] = 1
    h["late_sum"] = h["late_minutes"].fillna(0) * h["is_att"]
    g = h.groupby("patient_id")
    for c in ["one", "is_ns", "is_att", "is_late", "is_cx", "is_lcx", "is_rs", "late_sum"]:
        h["c_" + c] = g[c].cumsum()
    h["last_att_ts"] = h["resolved_at"].where(h["is_att"] == 1)
    h["last_att_ts"] = h.groupby("patient_id")["last_att_ts"].ffill()
    h["bad_wait_ts"] = h["resolved_at"].where(h["wait_minutes"] > 60)
    h["bad_wait_ts"] = h.groupby("patient_id")["bad_wait_ts"].ffill()
    h["last_ns_ts"] = h["resolved_at"].where(h["is_ns"] == 1)
    h["last_ns_ts"] = h.groupby("patient_id")["last_ns_ts"].ffill()
    h["last_status"] = fs
    h["last_wait"] = h["wait_minutes"]
    h["last_wait"] = h.groupby("patient_id")["last_wait"].ffill()
    # last three outcomes as a no-show streak count
    h["ns_last3"] = g["is_ns"].transform(lambda x: x.rolling(3, min_periods=1).sum())
    cols = ["c_one", "c_is_ns", "c_is_att", "c_is_late", "c_is_cx", "c_is_lcx", "c_is_rs", "c_late_sum",
            "last_att_ts", "bad_wait_ts", "last_ns_ts", "last_status", "last_res_ts", "last_wait", "ns_last3"]
    h["last_res_ts"] = h["resolved_at"]
    h = h.rename(columns={"resolved_at": "res_ts"})
    now = _asof(req, h, "T", "res_ts", "patient_id", cols)
    yr = _asof(req.assign(T365=req["T"] - 365 * DAY), h, "T365", "res_ts", "patient_id", ["c_one", "c_is_ns"], "_365")
    f = pd.DataFrame(index=req.index)
    n = now["c_one"].fillna(0)
    f["pt_prior_appts"] = n.values
    f["pt_prior_noshow"] = now["c_is_ns"].fillna(0).values
    f["pt_prior_attended"] = now["c_is_att"].fillna(0).values
    f["pt_prior_late_arrivals"] = now["c_is_late"].fillna(0).values
    f["pt_prior_cancel"] = now["c_is_cx"].fillna(0).values
    f["pt_prior_late_cancel"] = now["c_is_lcx"].fillna(0).values
    f["pt_prior_resched"] = now["c_is_rs"].fillna(0).values
    prior_rate = 0.12
    f["pt_noshow_rate_smooth"] = ((f["pt_prior_noshow"] + 3 * prior_rate) / (n.values + 3))
    f["pt_not_attend_rate_smooth"] = ((n.values - f["pt_prior_attended"] + 3 * 0.28) / (n.values + 3))
    f["pt_late_rate_smooth"] = (f["pt_prior_late_arrivals"] + 2 * 0.16) / (f["pt_prior_attended"] + 2)
    f["pt_avg_late_min"] = np.where(f["pt_prior_attended"] > 0, now["c_late_sum"].fillna(0).values / np.maximum(f["pt_prior_attended"], 1), np.nan)
    f["pt_appts_last_365d"] = (n - yr["c_one_365"].fillna(0)).values
    f["pt_noshow_last_365d"] = (now["c_is_ns"].fillna(0) - yr["c_is_ns_365"].fillna(0)).values
    T = req["T"].values
    f["pt_days_since_last_outcome"] = (T - now["last_res_ts"].values) / np.timedelta64(1, "D")
    f["pt_days_since_last_attended"] = (T - now["last_att_ts"].values) / np.timedelta64(1, "D")
    f["pt_days_since_last_noshow"] = (T - now["last_ns_ts"].values) / np.timedelta64(1, "D")
    f["pt_days_since_bad_wait"] = (T - now["bad_wait_ts"].values) / np.timedelta64(1, "D")
    f["pt_last_wait_min"] = now["last_wait"].values
    f["pt_last_status"] = now["last_status"].fillna("none").values
    f["pt_noshow_in_last3"] = now["ns_last3"].fillna(0).values
    f["pt_is_first_visit"] = (n.values == 0).astype(int)

    # continuity with this doctor
    hd = h[h["doctor_id"].notna()].copy()
    hd["pd"] = hd["patient_id"] + "|" + hd["doctor_id"]
    hd["c_att_doc"] = hd.groupby("pd")["is_att"].cumsum()
    hd["c_ns_doc"] = hd.groupby("pd")["is_ns"].cumsum()
    rq = req.assign(pd=req["patient_id"] + "|" + req["doctor_id"].fillna("none"))
    dd = _asof(rq, hd, "T", "res_ts", "pd", ["c_att_doc", "c_ns_doc"])
    f["pt_visits_with_this_doctor"] = dd["c_att_doc"].fillna(0).values
    f["pt_noshows_with_this_doctor"] = dd["c_ns_doc"].fillna(0).values
    return f


def _patient_engagement_history(t, req):
    """How this patient usually responds to reminders and calls (known 24h after each message)."""
    c = t["communications"].merge(t["appointments"][["appointment_id", "patient_id"]], on="appointment_id")
    c = c[c["purpose"].isin(["reminder_48h", "ai_call_24h"])].copy()
    c["known_ts"] = c["sent_at"] + DAY
    c = c.sort_values("known_ts", kind="stable")
    wa = c["purpose"] == "reminder_48h"
    c["wa_n"] = wa.astype(int)
    c["wa_read"] = (wa & c["read_at"].notna() & (c["read_at"] <= c["known_ts"])).astype(int)
    c["wa_conf"] = (wa & (c["response"] == "confirmed") & (c["response_at"] <= c["known_ts"])).astype(int)
    c["call_n"] = (~wa).astype(int)
    c["call_conn"] = ((~wa) & (c["call_connected"] == True)).astype(int)
    c["call_unsure"] = ((~wa) & (c["response"] == "unsure") & (c["response_at"] <= c["known_ts"])).astype(int)
    g = c.groupby("patient_id")
    cols = []
    for k in ["wa_n", "wa_read", "wa_conf", "call_n", "call_conn", "call_unsure"]:
        c["c_" + k] = g[k].cumsum()
        cols.append("c_" + k)
    m = _asof(req, c, "T", "known_ts", "patient_id", cols).fillna(0)
    f = pd.DataFrame(index=req.index)
    f["pt_hist_wa_read_rate"] = ((m["c_wa_read"] + 1.4) / (m["c_wa_n"] + 2)).values
    f["pt_hist_wa_confirm_rate"] = ((m["c_wa_conf"] + 0.8) / (m["c_wa_n"] + 2)).values
    f["pt_hist_call_connect_rate"] = ((m["c_call_conn"] + 1.3) / (m["c_call_n"] + 2)).values
    f["pt_hist_call_unsure_rate"] = ((m["c_call_unsure"] + 0.1) / (m["c_call_n"] + 2)).values
    f["pt_hist_messages"] = (m["c_wa_n"] + m["c_call_n"]).values
    return f


def _load_and_bundle(t, req):
    """Other active bookings of the same patient: busy patients and same-day bundles."""
    a = t["appointments"][["appointment_id", "patient_id", "booked_at", "scheduled_start"]].merge(
        t["appointment_outcomes"][["appointment_id", "cancel_ts", "reschedule_request_ts"]], on="appointment_id", how="left")
    end = a["cancel_ts"].fillna(a["reschedule_request_ts"]).fillna(a["scheduled_start"])
    end = end.where(end < a["scheduled_start"], a["scheduled_start"])
    ev = pd.concat([
        pd.DataFrame({"patient_id": a["patient_id"], "ts": a["booked_at"], "d": 1}),
        pd.DataFrame({"patient_id": a["patient_id"], "ts": end, "d": -1}),
    ]).sort_values("ts", kind="stable")
    ev["active"] = ev.groupby("patient_id")["d"].cumsum()
    m = _asof(req, ev, "T", "ts", "patient_id", ["active"], allow_exact=True)
    f = pd.DataFrame(index=req.index)
    f["pt_other_active_bookings"] = np.maximum(m["active"].fillna(1).values - 1, 0)
    a["pday"] = a["patient_id"] + "|" + a["scheduled_start"].dt.strftime("%Y-%m-%d")
    b = a[["pday", "booked_at"]].sort_values("booked_at", kind="stable").copy()
    b["n"] = b.groupby("pday").cumcount() + 1
    rq = req.assign(pday=req["patient_id"] + "|" + req["scheduled_start"].dt.strftime("%Y-%m-%d"))
    m2 = _asof(rq, b, "T", "booked_at", "pday", ["n"], allow_exact=True)
    f["pt_same_day_bookings"] = np.maximum(m2["n"].fillna(1).values - 1, 0)
    return f


def _unit_stats(t, req):
    """Rolling 90-day no-show rate and waiting time of the doctor (or service) - only past days."""
    a = t["appointments"][["appointment_id", "doctor_id", "service_id", "location_id"]].merge(
        t["appointment_outcomes"][["appointment_id", "final_status", "resolved_at", "wait_minutes"]], on="appointment_id")
    a = a[a["final_status"] != "hospital_cancelled"]
    a["unit"] = a["doctor_id"].fillna(a["service_id"] + "@" + a["location_id"])
    a["day"] = a["resolved_at"].dt.normalize()
    d = a.groupby(["unit", "day"]).agg(n=("appointment_id", "size"),
                                       ns=("final_status", lambda s: (s == "no_show").sum()),
                                       notatt=("final_status", lambda s: (~s.str.startswith("attended")).sum()),
                                       wsum=("wait_minutes", "sum"), wn=("wait_minutes", "count")).reset_index()
    d = d.sort_values("day")
    for c in ["n", "ns", "notatt", "wsum", "wn"]:
        d["c_" + c] = d.groupby("unit")[c].cumsum()
    d["known"] = d["day"] + DAY  # a day's numbers are known the next morning
    cols = ["c_n", "c_ns", "c_notatt", "c_wsum", "c_wn"]
    rq = req.assign(unit=req["doctor_id"].fillna(req["service_id"] + "@" + req["location_id"]))
    now = _asof(rq, d, "T", "known", "unit", cols, allow_exact=True).fillna(0)
    past = _asof(rq.assign(T90=rq["T"] - 90 * DAY), d, "T90", "known", "unit", cols, allow_exact=True).fillna(0)
    w = now - past.values
    f = pd.DataFrame(index=req.index)
    f["unit_volume_90d"] = w["c_n"].values
    f["unit_noshow_rate_90d"] = ((w["c_ns"] + 20 * 0.12) / (w["c_n"] + 20)).values
    f["unit_not_attend_rate_90d"] = ((w["c_notatt"] + 20 * 0.28) / (w["c_n"] + 20)).values
    f["unit_avg_wait_90d"] = np.where(w["c_wn"] > 0, w["c_wsum"] / np.maximum(w["c_wn"], 1), np.nan)
    return f


def _context(t, req):
    ctx = t["context_daily"].set_index("date")
    day = req["scheduled_start"].dt.normalize()
    c = ctx.reindex(day.values)
    f = pd.DataFrame(index=req.index)
    f["ctx_days_to_festival"] = c["days_to_nearest_festival"].values
    f["ctx_is_big_festival_day"] = c["festival_name"].isin(BIG_FESTIVALS).values.astype(int)
    f["ctx_is_public_holiday"] = c["is_public_holiday"].values.astype(int)
    f["ctx_is_long_weekend"] = c["is_long_weekend"].values.astype(int)
    f["ctx_is_wedding_season"] = c["is_wedding_season"].values.astype(int)
    f["ctx_is_exam_season"] = c["school_exam_season"].values.astype(int)
    hrs = (req["scheduled_start"] - req["T"]).dt.total_seconds().values / 3600
    f["ctx_disruption_known"] = np.where(hrs <= 36, (c["local_disruption"] != "").values.astype(int), 0)
    # monthly climate (always known) + forecast (known 5 days ahead)
    mm = req["scheduled_start"].dt.month.values
    f["clim_rain_mm"] = CLIMATE_NORMALS["rain_mm"][mm]
    f["clim_max_temp"] = CLIMATE_NORMALS["max_temp_c"][mm]
    f["clim_aqi"] = CLIMATE_NORMALS["aqi"][mm]
    fc = t["weather_forecasts"].set_index(["issued_on", "target_date"])
    key = pd.MultiIndex.from_arrays([req["T"].dt.normalize(), day])
    fr = fc.reindex(key)
    f["fc_rain_mm"] = fr["rain_mm_fc"].values
    f["fc_max_temp"] = fr["max_temp_c_fc"].values
    f["fc_aqi"] = fr["aqi_fc"].values
    f["fc_heavy_rain"] = (f["fc_rain_mm"] >= 40).astype(float).where(f["fc_rain_mm"].notna())
    return f


def _engagement_now(t, req):
    """What reminders, calls, replies and payments have happened for THIS appointment before T."""
    c = t["communications"]
    f = pd.DataFrame(index=req.index)
    T = req["T"].values
    for purpose, p in [("reminder_48h", "wa48"), ("ai_call_24h", "call24"), ("sms_3h", "sms3")]:
        x = c[c["purpose"] == purpose].drop_duplicates("appointment_id", keep="last").set_index("appointment_id")  # latest record wins (live updates)
        x = x.reindex(req["appointment_id"].values)
        sent = x["sent_at"].values
        is_sent = (~pd.isna(sent)) & (sent <= T)
        f[f"{p}_sent"] = is_sent.astype(int)
        if p == "sms3":
            continue
        f[f"{p}_hours_since_sent"] = np.where(is_sent, (T - sent) / np.timedelta64(1, "h"), np.nan)
        if p == "wa48":
            rd = x["read_at"].values
            f["wa48_read"] = np.where(is_sent, ((~pd.isna(rd)) & (rd <= T)).astype(int), np.nan)
            f["wa48_is_whatsapp"] = np.where(is_sent, (x["channel"].values == "whatsapp").astype(int), np.nan)
        else:
            conn_known = is_sent & (sent + np.timedelta64(5, "m") <= T)
            f["call24_connected"] = np.where(conn_known, (x["call_connected"].values == True).astype(int), np.nan)
            f["call24_ai_confidence"] = np.where(conn_known, x["ai_intent_confidence"].values.astype(float), np.nan)
        ra = x["response_at"].values
        known = is_sent & (~pd.isna(ra)) & (ra <= T)
        resp = np.where(known, x["response"].values, np.where(is_sent, "no_response_yet", "not_sent"))
        f[f"{p}_response"] = resp
    f["any_confirmed"] = ((f["wa48_response"] == "confirmed") | (f["call24_response"] == "confirmed")).astype(int)
    f["any_unsure"] = (f["call24_response"] == "unsure").astype(int)
    f["any_query_reply"] = ((f["wa48_response"] == "query") | (f["call24_response"] == "query")).astype(int)
    e = t["appointment_events"]
    q = e[e["event_type"] == "patient_query"].groupby("appointment_id")["event_ts"].min()
    qt = q.reindex(req["appointment_id"].values).values
    f["patient_asked_question"] = ((~pd.isna(qt)) & (qt <= T)).astype(int)
    p = t["payments"]
    pp = p[p["payment_type"] == "prepay"].groupby("appointment_id")["payment_ts"].min()
    pt = pp.reindex(req["appointment_id"].values).values
    f["paid_before_now"] = ((~pd.isna(pt)) & (pt <= T)).astype(int)
    return f


CAT_COLS = ["service_id", "visit_category", "specialty", "location_id", "booking_channel", "booked_by", "visit_type",
            "referral_source", "reason_group", "criticality", "payment_mode", "noshow_fee_policy", "prep_required",
            "gender", "preferred_language", "occupation_type", "payer_type", "usually_booked_by", "pt_last_status",
            "wa48_response", "call24_response", "seniority_level", "snapshot_kind", "doctor_id"]


def build_features(t, req):
    """req: DataFrame[appointment_id, T]. Returns one feature row per request (same order)."""
    req = req.reset_index(drop=True).copy()
    req["T"] = req["T"].astype(NS)
    a = t["appointments"].set_index("appointment_id")
    base = a.reindex(req["appointment_id"].values).reset_index()
    req = pd.concat([req, base.drop(columns=["appointment_id"])], axis=1)
    p = t["patients"].set_index("patient_id").reindex(req["patient_id"].values).reset_index(drop=True)
    d = t["doctors"].set_index("doctor_id").reindex(req["doctor_id"].values).reset_index(drop=True)
    s = t["services"].set_index("service_id").reindex(req["service_id"].values).reset_index(drop=True)

    f = pd.DataFrame(index=req.index)
    lead = (req["scheduled_start"] - req["booked_at"]).dt.total_seconds() / 86400
    f["lead_days"] = lead
    f["hours_to_appt"] = (req["scheduled_start"] - req["T"]).dt.total_seconds() / 3600
    f["hours_since_booking"] = (req["T"] - req["booked_at"]).dt.total_seconds() / 3600
    f["frac_wait_elapsed"] = f["hours_since_booking"] / np.maximum(lead * 24, 0.1)
    f["slot_hour"] = req["scheduled_start"].dt.hour + req["scheduled_start"].dt.minute / 60
    f["slot_dow"] = req["scheduled_start"].dt.dayofweek
    f["slot_month"] = req["scheduled_start"].dt.month
    f["booked_hour"] = req["booked_at"].dt.hour
    f["booked_same_day"] = (lead < 1).astype(int)
    for c in ["service_id", "location_id", "booking_channel", "booked_by", "visit_type", "referral_source", "reason_group",
              "criticality", "payment_mode", "noshow_fee_policy", "doctor_id"]:
        f[c] = req[c].fillna("none")
    for c in ["slot_minutes", "severity_score", "disease_stage", "reschedule_seq", "fee_inr", "amount_prepaid_inr",
              "noshow_fee_inr", "free_cancel_window_hours", "next_free_slot_days_at_booking"]:
        f[c] = req[c].astype(float)
    for c in ["is_free_followup", "rebook_after_noshow", "is_overbooked_slot"]:
        f[c] = req[c].astype(int)
    f["visit_category"] = s["visit_category"].values
    f["prep_required"] = s["prep_required"].values
    f["specialty"] = d["specialty"].fillna("none").values
    f["doc_years_exp"] = d["years_experience"].values
    f["seniority_level"] = d["seniority_level"].fillna("none").values
    f["doc_is_visiting"] = d["is_visiting_consultant"].astype(float).values
    f["doc_capacity"] = d["daily_capacity"].values
    rh = t["doctor_rating_history"].rename(columns={"as_of_date": "rts"})
    rr = _asof(req.assign(doctor_id=req["doctor_id"].fillna("none")), rh, "T", "rts", "doctor_id", ["rating", "rating_count"], allow_exact=True)
    f["doc_rating"] = rr["rating"].values
    f["doc_rating_count"] = rr["rating_count"].values

    age = req["scheduled_start"].dt.year - p["birth_year"].values
    f["age"] = age
    for c in ["gender", "preferred_language", "occupation_type", "payer_type", "usually_booked_by"]:
        f[c] = p[c].values
    for c in ["distance_km", "typical_travel_min", "chronic_count"]:
        f[c] = p[c].astype(float).values
    for c in ["has_own_vehicle", "is_out_of_town", "whatsapp_opt_in", "app_user", "has_diabetes", "has_hypertension",
              "has_cardiac", "has_ckd", "has_cancer", "has_mental_health", "is_pregnant"]:
        f[c] = p[c].astype(int).values
    f["tenure_days"] = (req["T"] - p["registered_at"].values).dt.total_seconds() / 86400
    f["travel_x_novehicle"] = f["typical_travel_min"] * (1 - f["has_own_vehicle"])

    f = pd.concat([f, _patient_history(t, req), _patient_engagement_history(t, req), _load_and_bundle(t, req),
                   _unit_stats(t, req), _context(t, req), _engagement_now(t, req)], axis=1)
    f["snapshot_kind"] = pd.cut(f["hours_to_appt"], [-1, 4, 24, 72, 1e9], labels=["lt4h", "4_24h", "1_3d", "gt3d"]).astype(str)
    for c in CAT_COLS:
        if c in f:
            f[c] = f[c].astype("category")
    return f


if __name__ == "__main__":
    import time
    t0 = time.time()
    t = load_tables()
    snaps = make_snapshots(t)
    print("snapshots", snaps.shape, snaps["snapshot"].value_counts().to_dict())
    X = build_features(t, snaps[["appointment_id", "T"]])
    out = pd.concat([snaps.reset_index(drop=True), X], axis=1)
    out.to_parquet(DATA / "training_snapshots.parquet", index=False)
    print("features", X.shape, f"{time.time() - t0:.0f}s")
