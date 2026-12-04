"""Realistic hospital simulator.

Creates every table in schema/schema.sql for a synthetic private multi-specialty
hospital in Gurugram, 30 months of bookings. The patient behaviour follows a
"hidden truth" built from published research:

  * each patient has a hidden reliability trait (so past behaviour predicts future)
  * plans can get disrupted between booking and the visit, more so with long lead times
  * disrupted patients either tell the hospital (cancel / reschedule) or silently skip
  * reminders and AI calls catch some silent skippers and reduce plain forgetting
  * money (prepaid, no-show fee), criticality, travel, weather and festivals matter
  * a bad waiting experience makes the next skip more likely

None of the hidden traits are written to the feature tables, the model has to
learn from what a real hospital could actually see.
"""
from __future__ import annotations

import heapq
import json
import math
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from config import (BIG_FESTIVALS, CITY, DATA, FESTIVALS, LOCATIONS, N_PATIENTS, SEED,
                    SERVICES, SIM_END, SIM_START, SPECIALTIES)

R = random.Random(SEED)
NP = np.random.default_rng(SEED)
H = pd.Timedelta(hours=1)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# --------------------------------------------------------------------------
# 1. Outside world: weather, air quality, festivals
# --------------------------------------------------------------------------
def make_context():
    days = pd.date_range(SIM_START - pd.Timedelta(days=45), SIM_END + pd.Timedelta(days=60), freq="D")
    m = days.month.values
    tmax_mean = np.array([0, 20, 24, 30, 36, 40, 39, 35, 33, 33, 32, 27, 22])[m]
    noise = np.zeros(len(days))
    for i in range(1, len(days)):
        noise[i] = 0.7 * noise[i - 1] + NP.normal(0, 1.6)
    tmax = tmax_mean + noise
    heat = (np.isin(m, [5, 6])) & (NP.random(len(days)) < 0.18)
    tmax = np.where(heat, tmax + NP.uniform(4, 8, len(days)), tmax)
    rain_p = np.array([0, .08, .08, .08, .05, .10, .25, .55, .55, .35, .07, .03, .05])[m]
    rain_scale = np.array([0, 6, 6, 5, 5, 8, 16, 24, 24, 18, 6, 4, 5])[m]
    raining = NP.random(len(days)) < rain_p
    rain = np.where(raining, NP.gamma(0.8, rain_scale), 0.0).round(1)
    tmax = np.where(rain > 20, tmax - 3, tmax)
    tmin = tmax - np.array([0, 12, 12, 13, 14, 13, 10, 7, 7, 8, 13, 14, 13])[m] + NP.normal(0, 1.2, len(days))
    aqi_base = np.array([0, 330, 250, 190, 200, 210, 160, 90, 80, 110, 260, 380, 340])[m]
    aqi = aqi_base * NP.lognormal(0, 0.22, len(days)) * np.where(rain > 5, 0.7, 1.0)
    fest = pd.Series(FESTIVALS)
    fest.index = pd.to_datetime(fest.index)
    for d in fest[fest == "Diwali"].index:  # firecracker spike
        mask = (days >= d) & (days < d + pd.Timedelta(days=6))
        aqi = np.where(mask, aqi + 160, aqi)
    aqi = np.clip(aqi, 30, 500).round()
    pressure = np.array([0, 1019, 1016, 1012, 1008, 1003, 998, 997, 999, 1004, 1010, 1015, 1018])[m] + NP.normal(0, 2.5, len(days))
    humidity = np.clip(np.array([0, 65, 55, 40, 30, 30, 50, 75, 80, 70, 55, 55, 65])[m] + NP.normal(0, 8, len(days)) + rain * 0.5, 10, 100)

    ctx = pd.DataFrame({"date": days, "city": CITY, "rain_mm": rain, "max_temp_c": tmax.round(1),
                        "min_temp_c": tmin.round(1), "aqi": aqi.astype(int), "humidity_pct": humidity.round().astype(int),
                        "pressure_hpa": pressure.round(1)})
    ctx["festival_name"] = ctx["date"].map(fest).fillna("")
    national = {"Independence Day", "Republic Day", "Gandhi Jayanti"}
    ctx["is_public_holiday"] = ctx["festival_name"].isin(BIG_FESTIVALS | national) | (ctx["date"].dt.dayofweek == 6)
    big_days = ctx.loc[ctx["festival_name"].isin(BIG_FESTIVALS), "date"].values
    diffs = np.abs((ctx["date"].values[:, None] - big_days[None, :]).astype("timedelta64[D]").astype(int))
    ctx["days_to_nearest_festival"] = diffs.min(axis=1)
    hol = ctx["festival_name"].isin(BIG_FESTIVALS | national).values
    dow = ctx["date"].dt.dayofweek.values
    lw = np.zeros(len(ctx), bool)
    for i in np.where(hol & np.isin(dow, [0, 4]))[0]:
        lw[max(0, i - 3): i + 4] = True
    ctx["is_long_weekend"] = lw & np.isin(dow, [4, 5, 6, 0])
    ctx["is_wedding_season"] = ctx["date"].dt.month.isin([11, 12, 1, 2]) | (
        ctx["date"].dt.month.isin([4, 5]) & (NP.random(len(ctx)) < 0.4))
    ctx["school_exam_season"] = ctx["date"].dt.month.isin([2, 3])
    disr = np.where(ctx["rain_mm"] >= 60, "waterlogging_alert", "")
    bandh = NP.random(len(ctx)) < 0.004
    disr = np.where(bandh, "bandh_strike", disr)
    ctx["local_disruption"] = disr

    # forecasts issued 0 to 5 days ahead
    rows = []
    for k in range(6):
        fc = pd.DataFrame({"target_date": ctx["date"], "city": CITY})
        fc["issued_on"] = fc["target_date"] - pd.Timedelta(days=k)
        miss = NP.random(len(ctx)) < (0.05 + 0.04 * k)
        fc["rain_mm_fc"] = np.where(miss, NP.gamma(0.6, 5, len(ctx)),
                                    ctx["rain_mm"] * NP.lognormal(0, 0.25 + 0.12 * k, len(ctx))).round(1)
        fc["max_temp_c_fc"] = (ctx["max_temp_c"] + NP.normal(0, 0.6 + 0.4 * k, len(ctx))).round(1)
        fc["aqi_fc"] = np.clip(ctx["aqi"] * NP.lognormal(0, 0.1 + 0.06 * k, len(ctx)), 20, 500).round().astype(int)
        rows.append(fc)
    forecasts = pd.concat(rows, ignore_index=True)[["issued_on", "target_date", "city", "rain_mm_fc", "max_temp_c_fc", "aqi_fc"]]
    return ctx, forecasts


# --------------------------------------------------------------------------
# 2. Master data
# --------------------------------------------------------------------------
def make_master():
    locations = pd.DataFrame(LOCATIONS, columns=["location_id", "name", "location_type", "lat", "lon",
                                                 "parking_score", "metro_distance_km", "opened_on"])
    services = pd.DataFrame([s[:9] for s in SERVICES], columns=[
        "service_id", "service_name", "department", "visit_category", "needs_doctor", "prep_required",
        "default_criticality", "typical_duration_min", "base_price_inr"])

    docs = []
    i = 0
    for spec, (_, share, fee_rng, _) in SPECIALTIES.items():
        n = max(2, round(share * 110))
        for _ in range(n):
            i += 1
            exp = int(np.clip(NP.gamma(3, 5), 2, 38))
            level = "director" if exp > 22 else ("senior_consultant" if exp > 11 else "consultant")
            rating = float(np.clip(NP.normal(4.05 + 0.012 * exp, 0.28), 2.9, 4.95))
            fee = int(round((fee_rng[0] + (fee_rng[1] - fee_rng[0]) * min(exp / 25, 1)) / 50) * 50)
            docs.append(dict(
                doctor_id=f"DR{i:03d}", specialty=spec, gender=R.choice(["M", "M", "F"]), years_experience=exp,
                seniority_level=level, is_visiting_consultant=R.random() < 0.15,
                teleconsult_enabled=R.random() < 0.6, consult_fee_inr=fee,
                daily_capacity=int(np.clip(NP.normal(28 if level != "director" else 22, 5), 12, 45)),
                home_location_id="LOC_S56" if R.random() < 0.2 else "LOC_MAIN",
                _rating0=rating,
                _delay=float(np.clip(8 + {"consultant": 5, "senior_consultant": 15, "director": 28}[level] + NP.normal(0, 8), 0, 90)),
                _popularity=float(np.clip((rating - 3.6) * 1.2 + exp / 20 + NP.normal(0, 0.3), 0.05, 3.5)),
            ))
    doctors = pd.DataFrame(docs)

    # monthly rating history
    rh = []
    months = pd.date_range(SIM_START - pd.offsets.MonthBegin(2), SIM_END, freq="MS")
    for d in docs:
        r, cnt = d["_rating0"], int(NP.integers(50, 900))
        for mth in months:
            r = float(np.clip(r + NP.normal(0, 0.03), 2.8, 4.98))
            cnt += int(NP.poisson(18 + 20 * d["_popularity"]))
            rh.append((d["doctor_id"], mth, round(r, 2), cnt))
    rating_hist = pd.DataFrame(rh, columns=["doctor_id", "as_of_date", "rating", "rating_count"])
    return locations, services, doctors, rating_hist


def make_patients():
    n = N_PATIENTS
    age_band = NP.choice(6, n, p=[0.15, 0.05, 0.30, 0.28, 0.16, 0.06])
    lo = np.array([0, 13, 18, 36, 56, 71])[age_band]
    hi = np.array([12, 17, 35, 55, 70, 90])[age_band]
    age = NP.integers(lo, hi + 1)
    birth_year = 2025 - age
    gender = np.where(NP.random(n) < 0.52, "F", "M")
    occ = []
    for a, g in zip(age, gender):
        if a < 22:
            occ.append("student")
        elif a >= 62:
            occ.append("retired")
        else:
            occ.append(R.choices(["salaried", "self_employed", "homemaker", "other"],
                                 [0.52, 0.22, 0.2 if g == "F" else 0.02, 0.06])[0])
    kind = NP.choice(3, n, p=[0.70, 0.20, 0.10])  # local, NCR, out of town
    dist = np.where(kind == 0, NP.lognormal(np.log(8), 0.6, n),
                    np.where(kind == 1, NP.uniform(20, 65, n), NP.uniform(120, 1300, n)))
    travel = np.where(kind == 2, 60 + dist * 0.9, 10 + dist * 3.0 * NP.uniform(0.8, 1.3, n))
    payer = NP.choice(["self_pay", "private_insurance", "corporate", "cghs_echs", "pmjay"], n,
                      p=[0.52, 0.20, 0.11, 0.08, 0.09])
    vehicle = NP.random(n) < np.where(np.isin(payer, ["private_insurance", "corporate"]), 0.75, 0.45)
    lang = NP.choice(["hindi", "english", "punjabi", "bengali", "other"], n, p=[0.55, 0.30, 0.06, 0.04, 0.05])
    wa = NP.random(n) < np.where(age > 70, 0.70, 0.9)
    app = NP.random(n) < np.where((age > 18) & (age < 45), 0.45, np.where(age >= 60, 0.10, 0.25))
    pref = np.where(app, "app", np.where(wa, "whatsapp", NP.choice(["sms", "call"], n)))
    pa = lambda base, slope: NP.random(n) < np.clip(base + slope * np.clip(age - 30, 0, None), 0, 0.9)
    diab, htn, card = pa(0.03, 0.006), pa(0.04, 0.008), pa(0.01, 0.004)
    ckd, cancer, mh = pa(0.005, 0.0012), pa(0.004, 0.0008), NP.random(n) < np.where((age > 16) & (age < 60), 0.05, 0.02)
    preg = (gender == "F") & (age >= 21) & (age <= 38) & (NP.random(n) < 0.12)
    chronic = diab.astype(int) + htn + card + ckd + cancer + mh
    usually = np.where((age < 14) | (age > 72), "family", np.where(payer == "corporate", NP.choice(["self", "corporate_desk"], n, p=[.7, .3]), "self"))
    reg_old = NP.random(n) < 0.45
    reg = np.where(reg_old,
                   (pd.Timestamp("2015-01-01") + pd.to_timedelta(NP.integers(0, 3300, n), "D")).values,
                   (SIM_START + pd.to_timedelta(NP.integers(0, (SIM_END - SIM_START).days - 20, n), "D")).values)
    # hidden traits (never exported into feature tables)
    rel = (NP.normal(0, 1, n) + 0.15 * (age > 50) - 0.25 * (payer == "pmjay") + 0.12 * (payer == "corporate")
           - 0.15 * ((age >= 18) & (age <= 30)))
    flaky = NP.normal(0, 1, n)
    digital = NP.normal(0, 1, n) + 0.6 * app - 0.5 * (age > 65)
    pats = pd.DataFrame(dict(
        patient_id=[f"P{i:06d}" for i in range(n)], registered_at=pd.to_datetime(reg), birth_year=birth_year,
        gender=gender, preferred_language=lang, occupation_type=occ,
        home_pincode=[f"12{R.randint(2000, 2099)}" if k < 2 else f"{R.randint(110, 855)}{R.randint(100, 999)}" for k in kind],
        distance_km=dist.round(1), typical_travel_min=travel.round().astype(int), has_own_vehicle=vehicle,
        is_out_of_town=kind == 2, payer_type=payer, whatsapp_opt_in=wa, app_user=app, preferred_channel=pref,
        has_diabetes=diab, has_hypertension=htn, has_cardiac=card, has_ckd=ckd, has_cancer=cancer,
        has_mental_health=mh, is_pregnant=preg, chronic_count=chronic, usually_booked_by=usually,
    ))
    hidden = pd.DataFrame(dict(patient_id=pats.patient_id, reliability=rel, flaky=flaky, digital=digital, age=age))
    return pats, hidden


# --------------------------------------------------------------------------
# 3. Behaviour engine
# --------------------------------------------------------------------------
class Sim:
    def __init__(self, ctx, doctors, services, patients, hidden):
        self.ctx = ctx.set_index("date")
        self.ctx_rec = {d: r for d, r in zip(self.ctx.index, self.ctx.to_dict("records"))}
        self.docs = doctors.set_index("doctor_id").to_dict("index")
        self.by_spec = doctors.groupby("specialty")["doctor_id"].apply(list).to_dict()
        self.svc = {s[0]: dict(zip(["service_id", "name", "dept", "cat", "needs_doctor", "prep", "crit", "dur", "price", "eff"], s))
                    for s in SERVICES}
        self.P = patients.set_index("patient_id").to_dict("index")
        self.Hd = hidden.set_index("patient_id").to_dict("index")
        self.appts, self.events, self.comms, self.pays, self.outs, self.avail, self.truth = [], [], [], [], [], [], []
        self.n = 0

    # ---- helpers ---------------------------------------------------------
    def cx(self, ts):
        return self.ctx_rec.get(pd.Timestamp(ts).normalize(), None)

    def next_free(self, doc, ts):
        d = self.docs[doc]
        season = 1.25 if ts.month in (8, 9, 12, 1) else 1.0
        base = 0.4 + d["_popularity"] ** 1.6 * 2.2 * season
        return round(max(0.0, R.gammavariate(1.5, base / 1.5)), 1)

    def slot_time(self, day, cat, spec=None):
        if cat == "lab_test" or cat == "health_checkup":
            h = R.uniform(7, 10)
        elif cat == "dialysis":
            h = R.choice([7, 12, 17])
        elif cat == "chemotherapy":
            h = R.uniform(9, 11.5)
        elif cat == "day_procedure":
            h = R.uniform(8, 11)
        elif cat == "teleconsult":
            h = R.uniform(10, 20)
        elif day.dayofweek == 6:
            h = R.uniform(9, 13)
        else:
            h = R.choice([R.uniform(9, 13.5), R.uniform(9, 13.5), R.uniform(14, 17), R.uniform(17, 20)])
        return day.normalize() + pd.Timedelta(minutes=int(h * 4) * 15)

    def book_time(self, sched, lead_days, channel):
        b = sched - pd.Timedelta(days=lead_days)
        if channel in ("desk_after_visit", "walk_in", "referral_desk"):
            hr = R.uniform(9, 19.5)
        elif channel == "call_centre":
            hr = R.uniform(8, 21)
        else:
            hr = R.choice([R.uniform(7, 23.9), R.uniform(9, 22), R.uniform(0, 23.9)])
        b = b.normalize() + pd.Timedelta(minutes=int(hr * 60))
        if b >= sched - pd.Timedelta(minutes=30):
            b = sched - pd.Timedelta(minutes=R.randint(30, 180))
        return b

    # ---- create an appointment row --------------------------------------
    def new_appt(self, pid, svc_id, doc, booked_at, sched, *, channel, visit_type, referral, severity,
                 crit, stage=0, free_fu=False, parent=None, seq=0, rebook=False, reason="", booked_by=None, nfree=None):
        p = self.P[pid]
        svc = self.svc[svc_id]
        self.n += 1
        aid = f"A{self.n:07d}"
        cat = svc["cat"]
        if doc and svc_id in ("SV_OPD", "SV_TELE"):
            fee = 0 if free_fu else int(self.docs[doc]["consult_fee_inr"] * (0.8 if svc_id == "SV_TELE" else 1))
        else:
            fee = int(svc["price"] * R.uniform(0.8, 1.3))
        # payment mode
        trend = (booked_at - SIM_START).days / 900
        payer = p["payer_type"]
        if fee == 0:
            pay = "pay_at_visit"
        elif payer == "pmjay" and cat in ("dialysis", "chemotherapy", "day_procedure"):
            pay = "govt_scheme"
        elif payer == "cghs_echs" and R.random() < 0.7:
            pay = "govt_scheme"
        elif payer == "private_insurance" and cat in ("day_procedure", "chemotherapy", "dialysis", "endoscopy") and R.random() < 0.8:
            pay = "insurance_cashless"
        elif payer == "corporate" and (cat == "health_checkup" or R.random() < 0.35):
            pay = "corporate_credit"
        else:
            base = {"app": 0.35, "website": 0.30, "aggregator": 0.5, "whatsapp_bot": 0.22, "call_centre": 0.07,
                    "desk_after_visit": 0.35, "walk_in": 0.6, "referral_desk": 0.3}[channel]
            if cat in ("health_checkup", "day_procedure", "imaging", "endoscopy"):
                base += 0.25
            pay = "prepaid_online" if R.random() < min(0.9, base + 0.22 * trend) else "pay_at_visit"
        prepaid = fee if pay == "prepaid_online" else 0
        policy, nfee = "none", 0
        if pay == "prepaid_online" and cat in ("imaging", "health_checkup", "endoscopy", "day_procedure"):
            policy, nfee = "forfeit_prepaid", prepaid
        elif booked_at >= pd.Timestamp("2025-07-01") and channel in ("app", "website", "aggregator") and doc \
                and self.docs[doc]["_popularity"] > 1.2:
            policy, nfee = ("forfeit_prepaid", prepaid) if prepaid else ("fixed_fee", 300)
        loc = "LOC_VIRTUAL" if cat == "teleconsult" else (
            self.docs[doc]["home_location_id"] if doc else "LOC_MAIN")
        if loc != "LOC_VIRTUAL" and sched >= pd.Timestamp("2026-01-05") and cat in ("opd_consult", "lab_test", "physiotherapy", "imaging") \
                and p["distance_km"] < 40 and R.random() < 0.22:
            loc = "LOC_S82"
        if nfree is None:
            nfree = self.next_free(doc, booked_at) if doc else round(R.uniform(0, 2), 1)
        overbook = bool(doc and self.docs[doc]["_popularity"] > 1.5 and R.random() < 0.06)
        row = dict(appointment_id=aid, patient_id=pid, doctor_id=doc, service_id=svc_id, location_id=loc,
                   booked_at=booked_at, scheduled_start=sched, slot_minutes=svc["dur"], booking_channel=channel,
                   booked_by=booked_by or p["usually_booked_by"], visit_type=visit_type, referral_source=referral,
                   reason_group=reason, severity_score=severity, criticality=crit, disease_stage=stage,
                   is_free_followup=free_fu, parent_appointment_id=parent, reschedule_seq=seq,
                   rebook_after_noshow=rebook, payment_mode=pay, fee_inr=fee, amount_prepaid_inr=prepaid,
                   noshow_fee_policy=policy, noshow_fee_inr=nfee,
                   free_cancel_window_hours=4 if cat in ("lab_test", "imaging") else 24,
                   next_free_slot_days_at_booking=nfree, is_overbooked_slot=overbook, created_by_user="system")
        self.appts.append(row)
        if doc:
            util = min(1.0, 0.45 + 0.18 * self.docs[doc]["_popularity"] + R.uniform(-0.1, 0.1))
            self.avail.append((doc, booked_at, nfree, round(util, 3)))
        self.ev(aid, booked_at, "booked", "desk" if channel in ("desk_after_visit", "walk_in", "referral_desk") else channel, "patient")
        if prepaid:
            self.pays.append((aid, booked_at + pd.Timedelta(minutes=R.randint(1, 20)), "prepay", prepaid, R.choice(["upi", "upi", "card"])))
            self.ev(aid, booked_at + pd.Timedelta(minutes=2), "payment_received", "app", "patient", {"amount": prepaid})
        return row

    def ev(self, aid, ts, etype, channel, actor, payload=None):
        self.events.append((aid, ts, etype, channel, actor, json.dumps(payload) if payload else None))

    # ---- the core: what happens to one appointment -----------------------
    def simulate(self, a, st):
        pid = a["patient_id"]
        p, hd = self.P[pid], self.Hd[pid]
        svc = self.svc[a["service_id"]]
        cat = svc["cat"]
        b, s = a["booked_at"], a["scheduled_start"]
        lead_h = (s - b).total_seconds() / 3600
        lead_d = lead_h / 24
        age = hd["age"]
        r, f, dg = hd["reliability"], hd["flaky"], hd["digital"]
        doc = self.docs[a["doctor_id"]] if a["doctor_id"] else None
        c = self.cx(s)
        prepaid = a["amount_prepaid_inr"] > 0
        feepol = a["noshow_fee_policy"] != "none"
        crit = a["criticality"]

        # ----- hospital side cancel (excluded from training labels) -----
        p_hc = 0.004 + (0.03 if doc and doc["is_visiting_consultant"] else 0) + (0.01 if cat == "day_procedure" else 0)
        if lead_h > 6 and R.random() < p_hc:
            t = b + (s - b) * R.uniform(0.2, 0.95)
            self.ev(a["appointment_id"], t, "hospital_cancelled", "call_centre", "hospital", {"reason": "doctor_unavailable"})
            out = self.base_out(a, "hospital_cancelled", t)
            out.update(cancel_ts=t, cancel_hours_before=round((s - t).total_seconds() / 3600, 1),
                       cancel_reason="doctor_unavailable", cancel_initiated_by="hospital")
            self.outs.append(out)
            nb = t + pd.Timedelta(minutes=R.randint(5, 90))
            ns = self.slot_time(s + pd.Timedelta(days=R.randint(1, 6)), cat)
            return [("rebook", nb, dict(kind="same", ns=ns, seq=a["reschedule_seq"], parent=a["appointment_id"],
                                        channel="call_centre", booked_by="hospital_staff", rebook=False))]

        # ----- will the patient's plan get disrupted before the visit? -----
        spec_eff = SPECIALTIES[doc["specialty"]][0] if (doc and cat in ("opd_consult", "teleconsult")) else 0.0
        D = -2.45 + spec_eff + svc["eff"] + 0.50 * math.log1p(max(lead_d, 0)) - 0.3 * (lead_d < 1)
        D += {"new": 0.25, "review_reports": -0.10}.get(a["visit_type"], 0.0)
        D += 0.35 * a["is_free_followup"] - 0.55 * prepaid - 0.30 * feepol
        D += {"pmjay": 0.3, "cghs_echs": 0.1, "private_insurance": -0.1}.get(p["payer_type"], 0.0)
        D += 0.2 if (p["payer_type"] == "corporate" and cat == "health_checkup") else 0.0
        D += -0.22 * (a["severity_score"] - 3)
        D += {"life_critical": -1.2, "urgent": -0.5, "important": -0.2}.get(crit, 0.0)
        D += -0.15 * (a["disease_stage"] >= 3)
        D += 0.25 if 18 <= age <= 35 else (0.10 if 13 <= age <= 17 else (-0.15 if 65 <= age < 80 else (0.15 if age >= 80 else 0)))
        D += 0.08 * (p["gender"] == "M")
        D += {"student": 0.15, "salaried": 0.05}.get(p["occupation_type"], 0.0)
        dist = p["distance_km"]
        D += 0.05 if dist < 5 else (0.25 if 20 <= dist < 80 else (-0.3 if p["is_out_of_town"] else 0))
        D += 0.2 if (not p["has_own_vehicle"] and dist > 15 and cat != "teleconsult") else 0
        if doc:
            rating = doc["_rating0"]
            D += -0.35 * (rating - 4.2) + 0.008 * (doc["_delay"] - 20) + 0.05 * doc["is_visiting_consultant"]
        nf = a["next_free_slot_days_at_booking"]
        D += 0.2 if nf <= 1 else (-0.15 if nf >= 10 else 0)
        D += {"aggregator": 0.35, "whatsapp_bot": 0.10, "app": -0.05, "website": 0.05, "desk_after_visit": -0.25,
              "walk_in": -0.4, "referral_desk": -0.1}.get(a["booking_channel"], 0.0)
        D += 0.1 * (a["booked_by"] == "family")
        D += {"health_camp": 0.6, "external_doctor": 0.15, "internal_doctor": -0.15, "corporate": 0.2}.get(a["referral_source"], 0.0)
        hr = s.hour + s.minute / 60
        D += 0.15 if (hr < 9 and cat not in ("lab_test", "health_checkup", "dialysis")) else (0.05 if hr >= 18 else 0)
        D += 0.15 if (p["occupation_type"] == "salaried" and s.dayofweek < 5 and 10 <= hr < 17) else 0
        D += {0: 0.08, 5: -0.05, 6: 0.10}.get(s.dayofweek, 0.0)
        if c:
            D += 0.45 if c["days_to_nearest_festival"] <= 2 else (0.15 if c["days_to_nearest_festival"] <= 5 else 0)
            D += 0.3 * c["is_long_weekend"] + 0.08 * c["is_wedding_season"]
            D += 0.15 * (c["school_exam_season"] and age < 18)
        D += {"LOC_S82": 0.30, "LOC_S56": 0.10}.get(a["location_id"], 0.0)
        D += 0.35 * min(a["reschedule_seq"], 3) + 0.3 * a["rebook_after_noshow"]
        if st["bad_exp_until"] is not None and b <= st["bad_exp_until"]:
            D += 0.35
        D += -1.0 * r + 0.25 * f + R.gauss(0, 0.5)
        p_dis = sigmoid(D)
        disrupted = R.random() < p_dis

        d_time = inform_time = None
        informs = resched = False
        if disrupted:
            u = R.betavariate(1.6, 1.0)
            d_time = b + (s - b) * u
            I = 0.2 + 0.9 * prepaid + 0.5 * feepol + 0.4 * p["whatsapp_opt_in"] + 0.3 * p["app_user"] + 0.6 * r \
                + 0.8 * p["is_out_of_town"] + 0.5 * (crit != "routine") - 0.3 * (p["payer_type"] == "pmjay") \
                - 0.4 * (18 <= age <= 35) + R.gauss(0, 0.5)
            informs = R.random() < sigmoid(I)
            if informs:
                inform_time = d_time + pd.Timedelta(hours=R.expovariate(1 / max(0.3, min(10.0, 0.3 * lead_h))))
                if inform_time > s - pd.Timedelta(minutes=15):
                    inform_time = None
                    informs = False

        # ----- reminders, AI calls, and what they reveal -----
        aid = a["appointment_id"]
        confirmed_any = read_any = False
        call_connected = False

        def state_at(t):
            if not disrupted or d_time > t:
                return "going"
            if informs and inform_time <= t:
                return "gone"
            return "silent" if not informs else "will_inform"

        def capture(t, via):
            nonlocal informs, inform_time
            informs, inform_time = True, t
            return via

        # booking confirmation message
        ch0 = "whatsapp" if p["whatsapp_opt_in"] else "sms"
        self.comm(aid, "booking_confirmation", ch0, b + pd.Timedelta(minutes=1), True, None, None, None, "no_response", None)

        # 48h WhatsApp / SMS reminder
        if lead_h >= 50:
            t = s - pd.Timedelta(hours=48) + pd.Timedelta(minutes=R.randint(-60, 60))
            stt = state_at(t)
            if stt != "gone":
                ch = "whatsapp" if p["whatsapp_opt_in"] else "sms"
                delivered = R.random() < (0.97 if ch == "whatsapp" else 0.94)
                read_at, resp, resp_at = None, "no_response", None
                if delivered and ch == "whatsapp" and R.random() < sigmoid(1.0 + 0.8 * dg - 0.8 * (age > 70 and a["booked_by"] != "family")):
                    read_at = t + pd.Timedelta(minutes=R.expovariate(1 / 90))
                    read_any = True
                    if stt == "going":
                        if R.random() < sigmoid(0.2 + 0.6 * r + 0.5 * dg):
                            resp = "confirmed"
                        elif R.random() < 0.04:
                            resp = "query"
                    elif stt == "silent":
                        x = R.random()
                        resp = "cancel" if x < 0.15 else ("reschedule" if x < 0.30 else ("confirmed" if x < 0.35 else "no_response"))
                    else:  # will_inform
                        resp = R.choice(["cancel", "reschedule"]) if R.random() < 0.5 else "no_response"
                    if resp != "no_response":
                        resp_at = read_at + pd.Timedelta(minutes=R.randint(1, 30))
                    if resp in ("cancel", "reschedule"):
                        capture(resp_at, "whatsapp")
                        resched = resp == "reschedule"
                    if resp == "confirmed":
                        confirmed_any = True
                    # payment link inside reminder (from Jul 2025)
                    if stt == "going" and not prepaid and a["fee_inr"] > 0 and t >= pd.Timestamp("2025-07-01") and R.random() < 0.08:
                        pt = read_at + pd.Timedelta(minutes=R.randint(2, 60))
                        self.pays.append((aid, pt, "prepay", a["fee_inr"], "upi"))
                        self.ev(aid, pt, "payment_received", "whatsapp", "patient", {"amount": a["fee_inr"], "late_prepay": True})
                        prepaid = True
                self.comm(aid, "reminder_48h", ch, t, delivered, read_at, None, None, resp, resp_at)

        # 24h AI voice call (agentic calling launched Jan 2025; before that human calls for procedures)
        if lead_h >= 27 and not confirmed_any:
            t = s - pd.Timedelta(hours=25) + pd.Timedelta(minutes=R.randint(-90, 90))
            ai_live = t >= pd.Timestamp("2025-01-01")
            do_call = ai_live or (cat in ("day_procedure", "endoscopy", "chemotherapy") and R.random() < 0.3)
            stt = state_at(t)
            if do_call and stt != "gone":
                ch = "ai_voice_call" if ai_live else "human_call"
                conn_logit = 0.6 + 0.3 * dg - 0.5 * (p["occupation_type"] == "salaried" and t.dayofweek < 5 and 10 <= t.hour < 17) + 0.3 * (age > 55)
                connected = R.random() < sigmoid(conn_logit)
                resp, resp_at, intent, conf, dur = "no_response", None, None, None, 0
                if connected:
                    call_connected = True
                    dur = R.randint(35, 150)
                    x = R.random()
                    if stt == "going":
                        resp = "confirmed" if x < 0.85 else ("unsure" if x < 0.93 else ("query" if x < 0.96 else "no_response"))
                    elif stt == "silent":
                        resp = "cancel" if x < 0.22 else ("reschedule" if x < 0.50 else ("unsure" if x < 0.75 else ("confirmed" if x < 0.87 else "no_response")))
                    else:
                        resp = R.choice(["cancel", "reschedule"]) if x < 0.7 else "unsure"
                    resp_at = t + pd.Timedelta(seconds=dur)
                    intent = {"confirmed": "will_attend", "unsure": "uncertain", "cancel": "cancel", "reschedule": "reschedule",
                              "query": "question", "no_response": "unclear"}[resp]
                    conf = round(min(0.99, max(0.4, R.gauss(0.86 if resp in ("confirmed", "cancel", "reschedule") else 0.6, 0.08))), 3)
                    if resp in ("cancel", "reschedule"):
                        capture(resp_at, ch)
                        resched = resp == "reschedule"
                    if resp == "confirmed":
                        confirmed_any = True
                self.comm(aid, "ai_call_24h", ch, t, connected, None, connected, dur, resp, resp_at, intent, conf)

        # 3h SMS with directions
        if lead_h >= 4 and state_at(s - 3 * H) != "gone" and cat != "teleconsult":
            self.comm(aid, "sms_3h", "sms", s - 3 * H, R.random() < 0.95, None, None, None, "no_response", None)

        # patient questions (engagement signal)
        if state_at(s) == "going" and lead_h > 12 and R.random() < (0.06 + 0.08 * (svc["prep"] != "none")):
            self.ev(aid, b + (s - b) * R.uniform(0.2, 0.9), "patient_query", "whatsapp", "patient", {"topic": "preparation" if svc["prep"] != "none" else "timing"})

        # ----- resolve -----
        followups = []
        if informs:
            # choose reschedule vs cancel (if not set by the channel)
            if not resched:
                Rz = 0.1 + 0.9 * prepaid + 0.6 * (crit != "routine") + 0.4 * (a["visit_type"] in ("follow_up", "session")) \
                     + 0.5 * p["is_out_of_town"] + 0.5 * f - 0.6 * (a["visit_type"] == "new" and a["severity_score"] <= 2) + R.gauss(0, 0.4)
                resched = R.random() < sigmoid(Rz)
            hb = (s - inform_time).total_seconds() / 3600
            if resched:
                self.ev(aid, inform_time, "reschedule_requested", "whatsapp", "patient")
                self.ev(aid, inform_time + pd.Timedelta(minutes=3), "rescheduled", "system", "hospital")
                out = self.base_out(a, "rescheduled", inform_time)
                out.update(reschedule_request_ts=inform_time, reschedule_hours_before=round(hb, 1))
                nb = inform_time + pd.Timedelta(minutes=3)
                shift = max(1, int(R.gammavariate(2, 3.5)))
                ns = self.slot_time(max(s, nb).normalize() + pd.Timedelta(days=shift), cat)
                if a["reschedule_seq"] < 4:
                    followups.append(("rebook", nb, dict(kind="same", ns=ns, seq=a["reschedule_seq"] + 1, parent=aid,
                                                         channel=R.choice(["whatsapp_bot", "call_centre", "app"]), booked_by=None, rebook=False, out=out)))
            else:
                status = "late_cancel" if hb < 24 else "cancelled"
                self.ev(aid, inform_time, "cancel_requested", "whatsapp", "patient")
                self.ev(aid, inform_time + pd.Timedelta(minutes=2), "cancelled", "system", "hospital")
                out = self.base_out(a, status, inform_time)
                out.update(cancel_ts=inform_time, cancel_hours_before=round(hb, 1), cancel_initiated_by="patient",
                           cancel_reason=R.choice(["feeling_better", "work_conflict", "travel", "family_reason", "cost", "went_elsewhere", "other"]))
                if prepaid and hb >= a["free_cancel_window_hours"]:
                    self.pays.append((aid, inform_time + 2 * H, "refund", -a["amount_prepaid_inr"], "upi"))
                if R.random() < 0.2:
                    nb = inform_time + pd.Timedelta(days=R.expovariate(1 / 8))
                    followups.append(("rebook", nb, dict(kind="same", ns=None, seq=0, parent=aid, channel=None, booked_by=None, rebook=False)))
            self.outs.append(out)
            self.truth.append((aid, p_dis, disrupted, informs))
            return followups

        # attended or no-show
        if disrupted:
            no_show = True
        else:
            forget = 0.0 if (read_any or call_connected or lead_d < 3) else 0.55
            Q = -3.9 + forget + 0.25 * math.log1p(lead_d) - 0.5 * r + R.gauss(0, 0.4)
            if cat == "teleconsult":
                Q -= 0.5
            elif c:
                Q += 0.9 if c["rain_mm"] >= 40 else (0.35 if c["rain_mm"] >= 15 else 0)
                Q += 0.4 * (c["max_temp_c"] >= 44) + 0.35 * (c["aqi"] >= 400)
                Q += 0.7 * (c["festival_name"] in BIG_FESTIVALS) + 0.3 * (c["is_public_holiday"] and s.dayofweek != 6)
                Q += 0.5 * (c["local_disruption"] == "bandh_strike")
                Q += 0.3 * (dist > 30 and not p["has_own_vehicle"])
            Q += 0.2 * (hr < 9 and cat not in ("lab_test", "health_checkup", "dialysis"))
            no_show = R.random() < sigmoid(Q)
            if no_show and R.random() < 0.2:  # calls same morning to cancel
                t = s - pd.Timedelta(minutes=R.randint(20, 240))
                if t > b:
                    self.ev(aid, t, "cancel_requested", "call_centre", "patient")
                    out = self.base_out(a, "late_cancel", t)
                    out.update(cancel_ts=t, cancel_hours_before=round((s - t).total_seconds() / 3600, 1),
                               cancel_initiated_by="patient", cancel_reason="unwell_or_weather")
                    self.outs.append(out)
                    self.truth.append((aid, p_dis, disrupted, True))
                    return followups

        if no_show:
            t = s + H
            self.ev(aid, t, "marked_no_show", "system", "hospital")
            out = self.base_out(a, "no_show", t)
            if a["noshow_fee_policy"] == "fixed_fee":
                out["noshow_fee_charged_inr"] = a["noshow_fee_inr"]
                self.pays.append((aid, t + H, "noshow_fee", a["noshow_fee_inr"], "card"))
                self.ev(aid, t + H, "noshow_fee_charged", "system", "hospital", {"amount": a["noshow_fee_inr"]})
            elif a["noshow_fee_policy"] == "forfeit_prepaid":
                out["noshow_fee_charged_inr"] = a["amount_prepaid_inr"]
            self.outs.append(out)
            self.truth.append((aid, p_dis, disrupted, False))
            if R.random() < 0.35:
                nb = s + pd.Timedelta(days=R.expovariate(1 / 7), hours=R.uniform(1, 10))
                followups.append(("rebook", nb, dict(kind="same", ns=None, seq=0, parent=aid, channel=None, booked_by=None, rebook=True)))
            return followups

        # attended
        if cat == "teleconsult":
            late = R.gauss(-2, 6)
        else:
            late = -6 + 0.12 * min(p["typical_travel_min"], 150) + 7 * (hr < 9) + 4 * (age > 70) - 5 * r + R.gauss(0, 12)
            if c:
                late += 15 * (c["rain_mm"] >= 40) + 6 * (15 <= c["rain_mm"] < 40) + 5 * (c["aqi"] >= 400 and hr < 10)
            if p["is_out_of_town"]:
                late -= 10
        late = int(round(late))
        ci = s + pd.Timedelta(minutes=late)
        status = "attended_late" if late > 15 else "attended_on_time"
        wait = max(0, int((doc["_delay"] if doc else 12) + R.gauss(0, 15) + 10 * a["is_overbooked_slot"]))
        dur = max(5, int(R.gauss(svc["dur"], svc["dur"] * 0.2)))
        self.ev(aid, ci, "checked_in", "desk", "patient")
        self.ev(aid, ci + pd.Timedelta(minutes=wait), "consult_started", "desk", "hospital")
        self.ev(aid, ci + pd.Timedelta(minutes=wait + dur), "consult_ended", "desk", "hospital")
        if not prepaid and a["fee_inr"] > 0 and a["payment_mode"] == "pay_at_visit":
            self.pays.append((aid, ci + pd.Timedelta(minutes=wait + dur + 5), "pay_at_visit", a["fee_inr"], R.choice(["upi", "cash", "card"])))
        out = self.base_out(a, status, ci)
        fb = int(min(5, max(1, round(5 - wait / 30 + R.gauss(0, 0.7))))) if R.random() < 0.3 else None
        out.update(check_in_ts=ci, late_minutes=late, wait_minutes=wait, consult_duration_min=dur,
                   left_without_seen=wait > 120 and R.random() < 0.3, patient_feedback_score=fb)
        self.outs.append(out)
        self.truth.append((aid, p_dis, disrupted, None))
        st["bad_exp_until"] = (ci + pd.Timedelta(days=180)) if wait > 60 else st["bad_exp_until"]
        end = ci + pd.Timedelta(minutes=wait + dur)
        followups.append(("done", end, dict(appt=a)))
        return followups

    def base_out(self, a, status, resolved):
        return dict(appointment_id=a["appointment_id"], final_status=status, resolved_at=resolved,
                    cancel_ts=None, cancel_hours_before=None, cancel_reason=None, cancel_initiated_by=None,
                    reschedule_request_ts=None, reschedule_hours_before=None, new_appointment_id=None,
                    times_rescheduled_total=a["reschedule_seq"], check_in_ts=None, late_minutes=None, wait_minutes=None,
                    consult_duration_min=None, left_without_seen=False, noshow_fee_charged_inr=0, patient_feedback_score=None)

    def comm(self, aid, purpose, ch, sent, delivered, read_at, connected, dur, resp, resp_at, intent=None, conf=None):
        self.comms.append((aid, purpose, ch, R.choice(["A", "B"]), None, sent, delivered, read_at, connected, dur, resp, resp_at, intent, conf))
        self.ev(aid, sent, "reminder_sent", ch, "ai_agent" if ch == "ai_voice_call" else "system", {"purpose": purpose})
        if resp == "confirmed":
            self.ev(aid, resp_at, "patient_confirmed", ch, "patient")
        elif resp == "unsure":
            self.ev(aid, resp_at, "patient_unsure", ch, "patient")


# --------------------------------------------------------------------------
# 4. Episodes of care per patient
# --------------------------------------------------------------------------
REASONS = {
    "General Medicine": "fever_infection", "Cardiology": "circulatory", "Orthopedics": "musculoskeletal",
    "Obstetrics & Gynecology": "pregnancy_gyn", "Pediatrics": "child_health", "Dermatology": "skin",
    "ENT": "ear_nose_throat", "Ophthalmology": "eye", "Psychiatry": "mental_behavioural", "Endocrinology": "endocrine_diabetes",
    "Gastroenterology": "digestive", "Neurology": "nervous_system", "Nephrology": "kidney", "Medical Oncology": "neoplasm",
    "Pulmonology": "respiratory", "Urology": "genitourinary", "Dental": "dental", "Dietetics": "nutrition",
}


def pick_specialty(p, age):
    w = {k: v[1] for k, v in SPECIALTIES.items()}
    if age < 14:
        return "Pediatrics" if R.random() < 0.8 else R.choice(["ENT", "Dermatology", "Dental", "Ophthalmology"])
    w["Pediatrics"] = 0
    if p["gender"] == "M":
        w["Obstetrics & Gynecology"] = 0
    if p["is_pregnant"]:
        w["Obstetrics & Gynecology"] += 1.2
    for flag, sp, add in [("has_diabetes", "Endocrinology", .25), ("has_hypertension", "Cardiology", .15), ("has_cardiac", "Cardiology", .4),
                          ("has_ckd", "Nephrology", .5), ("has_cancer", "Medical Oncology", .7), ("has_mental_health", "Psychiatry", .35)]:
        if p[flag]:
            w[sp] += add
    ks = list(w)
    return R.choices(ks, [w[k] for k in ks])[0]


def run_patient(sim: Sim, pid: str):
    p, hd = sim.P[pid], sim.Hd[pid]
    age = hd["age"]
    start = max(p["registered_at"], SIM_START)
    years = (SIM_END - start).days / 365
    if years <= 0.05:
        return
    lam = (0.75 + 0.5 * p["chronic_count"] + 0.35 * (age > 60) + 1.2 * p["is_pregnant"]) * (0.5 if p["is_out_of_town"] else 1)
    st = dict(bad_exp_until=None, last_doc={}, seen_spec=set())
    heap = []
    k = 0

    def push(t, item):
        nonlocal k
        k += 1
        heapq.heappush(heap, (t, k, item))

    month_w = np.array([1, 1.15, 1.0, 0.95, 0.95, 0.9, 0.9, 1.0, 1.2, 1.2, 1.05, 1.0, 1.15])
    for _ in range(np.random.poisson(lam * years)):
        while True:
            t = start + pd.Timedelta(minutes=R.randint(0, int((SIM_END - start).total_seconds() // 60) - 1))
            if R.random() < month_w[t.month] / 1.2:
                break
        x = R.random()
        kind = "consult" if x < 0.74 else ("checkup" if x < 0.80 + 0.08 * (p["payer_type"] == "corporate") else ("diag" if x < 0.93 else "vacc"))
        push(t, ("root", kind))
    # long-running series
    if p["has_ckd"] and R.random() < 0.3:
        push(start + pd.Timedelta(days=R.randint(0, 200)), ("series", "SV_DIALYSIS", 0))
    if p["has_cancer"] and R.random() < 0.5:
        push(start + pd.Timedelta(days=R.randint(0, 500)), ("series", "SV_CHEMO", 0))

    while heap:
        t, _, item = heapq.heappop(heap)
        if t > SIM_END:
            continue
        if item[0] == "root":
            kind = item[1]
            if kind == "consult":
                spec = pick_specialty(p, age)
                tele = False
                book_consult(sim, pid, spec, t, st, push, tele)
            elif kind == "checkup":
                lead = R.randint(2, 30)
                sched = sim.slot_time(t + pd.Timedelta(days=lead), "health_checkup")
                a = sim.new_appt(pid, "SV_CHECKUP", None, sim.book_time(sched, lead, "website"), sched,
                                 channel=R.choice(["website", "app", "call_centre", "aggregator"]), visit_type="checkup",
                                 referral="corporate" if p["payer_type"] == "corporate" else "self", severity=1, crit="routine",
                                 reason="preventive", booked_by="corporate_desk" if p["payer_type"] == "corporate" and R.random() < 0.5 else None)
                handle(sim, a, st, push)
            elif kind == "diag":
                svc = R.choices(["SV_LAB", "SV_XRAY", "SV_USG", "SV_CT", "SV_MRI", "SV_ECHO"], [5, 2, 2, 1, 1, 1])[0]
                lead = R.choice([0, 0, 1, 1, 2, 3, 5])
                sched = sim.slot_time(t + pd.Timedelta(days=lead), sim.svc[svc]["cat"])
                ch = R.choice(["call_centre", "whatsapp_bot", "app", "walk_in"]) if lead > 0 else "walk_in"
                a = sim.new_appt(pid, svc, None, sim.book_time(sched, lead, ch), sched, channel=ch, visit_type="procedure",
                                 referral=R.choice(["external_doctor", "external_doctor", "self", "health_camp"]),
                                 severity=R.randint(1, 3), crit=sim.svc[svc]["crit"], reason="investigation")
                handle(sim, a, st, push)
            elif kind == "vacc":
                lead = R.randint(1, 20)
                sched = sim.slot_time(t + pd.Timedelta(days=lead), "vaccination")
                ch = R.choice(["whatsapp_bot", "call_centre", "app"])
                a = sim.new_appt(pid, "SV_VACC", None, sim.book_time(sched, lead, ch), sched, channel=ch, visit_type="procedure",
                                 referral="self", severity=1, crit="routine", reason="preventive")
                handle(sim, a, st, push)
        elif item[0] == "series":
            _, svc, n_done = item
            cat = sim.svc[svc]["cat"]
            if svc == "SV_DIALYSIS":
                # book next 4 weeks of 2 sessions per week, then roll
                days = [d for d in range(0, 28) if (t + pd.Timedelta(days=d)).dayofweek in (0, 3)]
                for d in days:
                    sched = sim.slot_time(t.normalize() + pd.Timedelta(days=d + 2), cat)
                    a = sim.new_appt(pid, svc, None, t, sched, channel="desk_after_visit", visit_type="session",
                                     referral="internal_doctor", severity=4, crit="life_critical", stage=5, reason="kidney")
                    handle(sim, a, st, push)
                if n_done < 18:
                    push(t + pd.Timedelta(days=28), ("series", svc, n_done + 1))
            else:
                sched = sim.slot_time(t.normalize() + pd.Timedelta(days=R.randint(3, 10)), cat)
                a = sim.new_appt(pid, svc, None, t, sched, channel="desk_after_visit", visit_type="session",
                                 referral="internal_doctor", severity=4, crit="life_critical", stage=R.randint(2, 4), reason="neoplasm")
                handle(sim, a, st, push, series_next=(svc, n_done))
        elif item[0] == "rebook":
            info = item[1]
            src = next_src(sim, info["parent"])
            ns = info["ns"]
            svc = src["service_id"]
            cat = sim.svc[svc]["cat"]
            if ns is None:
                ns = sim.slot_time(t.normalize() + pd.Timedelta(days=R.randint(1, 10)), cat)
            if ns <= t:
                ns = sim.slot_time(t.normalize() + pd.Timedelta(days=1), cat)
            ch = info["channel"] or R.choice(["call_centre", "whatsapp_bot", "app"])
            a = sim.new_appt(pid, svc, src["doctor_id"], t, ns, channel=ch, visit_type=src["visit_type"],
                             referral=src["referral_source"], severity=src["severity_score"], crit=src["criticality"],
                             stage=src["disease_stage"], free_fu=src["is_free_followup"], parent=info["parent"],
                             seq=info["seq"], rebook=info["rebook"], reason=src["reason_group"], booked_by=info["booked_by"])
            if "out" in info:
                info["out"]["new_appointment_id"] = a["appointment_id"]
            handle(sim, a, st, push)
        elif item[0] == "downstream":
            item[1](t)


_APPT_INDEX = {}


def next_src(sim, aid):
    return _APPT_INDEX[aid]


def handle(sim, a, st, push, series_next=None):
    _APPT_INDEX[a["appointment_id"]] = a
    for kind, t, info in sim.simulate(a, st):
        if kind == "rebook":
            push(t, ("rebook", info))
        elif kind == "done":
            spawn_downstream(sim, info["appt"], t, st, push)
            if series_next:
                svc, n = series_next
                if n < 6:
                    push(t + pd.Timedelta(minutes=30), ("series", svc, n + 1))


def book_consult(sim, pid, spec, t, st, push, tele=False, visit_type=None, free_fu=False, sched=None, channel=None, referral=None, parent=None):
    p, hd = sim.P[pid], sim.Hd[pid]
    doc = st["last_doc"].get(spec) if (spec in st["last_doc"] and R.random() < 0.8) else R.choice(sim.by_spec[spec])
    if tele and not sim.docs[doc]["teleconsult_enabled"]:
        tele = False
    vt = visit_type or ("follow_up" if spec in st["seen_spec"] else "new")
    nf = sim.next_free(doc, t)
    if sched is None:
        x = R.random()
        same_day_p = 0.25 if nf < 1 else (0.08 if nf < 4 else 0.03)
        if x < same_day_p:
            lead = 0
        elif x < same_day_p + 0.18 and nf < 2:
            lead = 1
        else:
            lead = int(round(nf + R.expovariate(1 / 2.5)))
        sched = sim.slot_time(t.normalize() + pd.Timedelta(days=lead), "teleconsult" if tele else "opd_consult")
        if sched <= t:
            sched = sim.slot_time(t.normalize() + pd.Timedelta(days=1), "opd_consult")
        channel = channel or (R.choices(["walk_in", "call_centre", "website", "app", "whatsapp_bot", "aggregator"],
                                        [3, 6, 3, 3, 2, 3])[0] if lead > 0 else R.choice(["walk_in", "call_centre", "app"]))
        booked = t
    else:
        booked = t
        channel = channel or "desk_after_visit"
    sev = R.choices([1, 2, 3, 4, 5], [2, 4, 3, 1.2, 0.3])[0] if vt == "new" else R.choice([2, 2, 3, 3, 4])
    stage = 0
    if spec == "Nephrology" and p["has_ckd"]:
        stage = R.randint(2, 5)
    if spec == "Medical Oncology" and p["has_cancer"]:
        stage = R.randint(1, 4)
    crit = "urgent" if sev >= 4 else ("important" if (stage >= 3 or spec in ("Medical Oncology",) or p["is_pregnant"] and spec == "Obstetrics & Gynecology") else "routine")
    ref = referral or (R.choices(["self", "internal_doctor", "external_doctor", "corporate", "health_camp"], [60, 12, 15, 6, 4])[0] if vt == "new" else "self")
    a = sim.new_appt(pid, "SV_TELE" if tele else "SV_OPD", doc, booked, sched, channel=channel, visit_type=vt, referral=ref,
                     severity=sev, crit=crit, stage=stage, free_fu=free_fu, parent=parent, reason=REASONS[spec], nfree=nf)
    handle(sim, a, st, push)


def spawn_downstream(sim, a, end, st, push):
    """After an attended visit, book what the doctor ordered."""
    pid = a["patient_id"]
    p = sim.P[pid]
    if a["service_id"] not in ("SV_OPD", "SV_TELE"):
        return
    doc = a["doctor_id"]
    spec = sim.docs[doc]["specialty"]
    st["last_doc"][spec] = doc
    st["seen_spec"].add(spec)
    chronic = p["chronic_count"] > 0
    diag_day = None
    if R.random() < 0.45 and a["service_id"] == "SV_OPD":
        opts = {"Cardiology": ["SV_ECHO", "SV_LAB"], "Gastroenterology": ["SV_ENDO", "SV_USG", "SV_LAB"],
                "Orthopedics": ["SV_XRAY", "SV_MRI"], "Neurology": ["SV_MRI", "SV_CT"], "Obstetrics & Gynecology": ["SV_USG", "SV_LAB"],
                "Pulmonology": ["SV_XRAY", "SV_CT", "SV_LAB"], "Urology": ["SV_USG", "SV_LAB"]}.get(spec, ["SV_LAB", "SV_XRAY", "SV_USG"])
        for svc in R.sample(opts, k=min(len(opts), R.choice([1, 1, 2]))):
            lead = R.choice([0, 1, 1, 2, 3]) if svc != "SV_MRI" else R.randint(1, 5)
            day = end.normalize() + pd.Timedelta(days=lead)
            sched = sim.slot_time(day, sim.svc[svc]["cat"])
            if sched <= end:
                sched = sim.slot_time(day + pd.Timedelta(days=1), sim.svc[svc]["cat"])
            diag_day = max(diag_day or sched, sched)
            b = end + pd.Timedelta(minutes=R.randint(3, 25))
            push(b, ("downstream", lambda bt, svc=svc, sched=sched: handle(sim, sim.new_appt(
                pid, svc, None, bt, sched, channel="desk_after_visit", visit_type="procedure", referral="internal_doctor",
                severity=a["severity_score"], crit=sim.svc[svc]["crit"], stage=a["disease_stage"], reason=a["reason_group"]), st, push)))
    b = end + pd.Timedelta(minutes=R.randint(5, 30))
    tele = R.random() < (0.08 + 0.10 * ((end - SIM_START).days / 900))
    if diag_day is not None and R.random() < 0.7:
        sched = sim.slot_time(diag_day + pd.Timedelta(days=R.randint(1, 3)), "opd_consult")
        free = (sched - a["scheduled_start"]).days <= 7
        push(b, ("downstream", lambda bt, sched=sched, free=free: book_consult(
            sim, pid, spec, bt, st, push, tele=tele, visit_type="review_reports", free_fu=free, sched=sched,
            channel="desk_after_visit", referral="internal_doctor", parent=a["appointment_id"])))
    elif R.random() < (0.6 if chronic else 0.3):
        days = SPECIALTIES[spec][3] if chronic else R.randint(5, 10)
        days = max(3, int(days * R.uniform(0.8, 1.2)))
        sched = sim.slot_time(end.normalize() + pd.Timedelta(days=days), "opd_consult")
        free = days <= 7
        ch = "desk_after_visit" if days <= 21 or R.random() < 0.5 else None
        bt0 = b if ch else end + pd.Timedelta(days=days * R.uniform(0.3, 0.9))
        push(bt0, ("downstream", lambda bt, sched=sched, free=free, ch=ch: book_consult(
            sim, pid, spec, bt, st, push, tele=tele, visit_type="follow_up", free_fu=free,
            sched=sched if ch else None, channel=ch, referral="internal_doctor", parent=a["appointment_id"])))
    if spec in ("Orthopedics", "Gastroenterology", "Urology", "Obstetrics & Gynecology") and R.random() < 0.05:
        sched = sim.slot_time(end.normalize() + pd.Timedelta(days=R.randint(3, 20)), "day_procedure")
        push(b, ("downstream", lambda bt, sched=sched: handle(sim, sim.new_appt(
            pid, "SV_DAYCARE", doc, bt, sched, channel="desk_after_visit", visit_type="procedure", referral="internal_doctor",
            severity=4, crit="urgent", reason=a["reason_group"]), st, push)))
    if spec == "Orthopedics" and R.random() < 0.25:
        n = R.randint(5, 10)
        d0 = end.normalize() + pd.Timedelta(days=R.randint(1, 3))
        for i in range(n):
            sched = sim.slot_time(d0 + pd.Timedelta(days=i * R.choice([2, 2, 3])), "physiotherapy")
            push(b, ("downstream", lambda bt, sched=sched: handle(sim, sim.new_appt(
                pid, "SV_PHYSIO", None, bt, sched, channel="desk_after_visit", visit_type="session", referral="internal_doctor",
                severity=2, crit="routine", reason="musculoskeletal"), st, push)))
    if spec == "Dental" and R.random() < 0.3:
        sched = sim.slot_time(end.normalize() + pd.Timedelta(days=R.randint(2, 14)), "dental")
        push(b, ("downstream", lambda bt, sched=sched: handle(sim, sim.new_appt(
            pid, "SV_DENTAL", doc, bt, sched, channel="desk_after_visit", visit_type="procedure", referral="internal_doctor",
            severity=2, crit="routine", reason="dental"), st, push)))


# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    np.random.seed(SEED)
    ctx, fc = make_context()
    locations, services, doctors, rating_hist = make_master()
    patients, hidden = make_patients()
    sim = Sim(ctx, doctors, services, patients, hidden)
    for i, pid in enumerate(patients["patient_id"]):
        run_patient(sim, pid)
        if i % 5000 == 0:
            print(f"  patients {i:>6}  appointments {sim.n:>7}  {time.time() - t0:5.0f}s", flush=True)

    DATA.mkdir(exist_ok=True)
    appts = pd.DataFrame(sim.appts)
    appts = appts[appts["scheduled_start"] <= SIM_END]
    outs = pd.DataFrame(sim.outs)
    outs = outs[outs["appointment_id"].isin(appts["appointment_id"])]
    events = pd.DataFrame(sim.events, columns=["appointment_id", "event_ts", "event_type", "channel", "actor", "payload"])
    events = events[events["appointment_id"].isin(appts["appointment_id"])].sort_values(["appointment_id", "event_ts"])
    comms = pd.DataFrame(sim.comms, columns=["appointment_id", "purpose", "channel", "message_variant", "language", "sent_at",
                                             "delivered", "read_at", "call_connected", "call_duration_sec", "response",
                                             "response_at", "ai_detected_intent", "ai_intent_confidence"])
    comms = comms[comms["appointment_id"].isin(appts["appointment_id"])]
    lang = patients.set_index("patient_id")["preferred_language"]
    comms["language"] = comms["appointment_id"].map(appts.set_index("appointment_id")["patient_id"]).map(lang)
    pays = pd.DataFrame(sim.pays, columns=["appointment_id", "payment_ts", "payment_type", "amount_inr", "method"])
    avail = pd.DataFrame(sim.avail, columns=["doctor_id", "snapshot_ts", "next_free_slot_days", "utilisation_next_7d"])
    truth = pd.DataFrame(sim.truth, columns=["appointment_id", "p_disrupt", "disrupted", "informed"])

    doctors_out = doctors[[c for c in doctors.columns if not c.startswith("_")]]
    for name, df in dict(locations=locations, services=services, doctors=doctors_out, doctor_rating_history=rating_hist,
                         patients=patients, appointments=appts, appointment_events=events, communications=comms,
                         payments=pays, appointment_outcomes=outs, doctor_availability_snapshots=avail,
                         context_daily=ctx, weather_forecasts=fc).items():
        df.to_parquet(DATA / f"{name}.parquet", index=False)
    hidden_dir = DATA / "_hidden_truth"
    hidden_dir.mkdir(exist_ok=True)
    hidden.to_parquet(hidden_dir / "patient_traits.parquet", index=False)
    truth.to_parquet(hidden_dir / "appointment_truth.parquet", index=False)
    print(f"done in {time.time() - t0:.0f}s: {len(appts):,} appointments, {len(events):,} events, {len(comms):,} messages")
    print(outs["final_status"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
