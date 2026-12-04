"""Live scoring: probabilities, plain-language reasons, risk tier, next best action, overbooking advice."""
from __future__ import annotations

import math

import joblib
import numpy as np
import pandas as pd

from config import CLASSES, MODELS
from features import NS, build_features
from modeling import softmax

# Feature -> reason group. Contributions are summed per group so one idea = one reason.
GROUPS = {
    "Past attendance": ["pt_prior_appts", "pt_prior_noshow", "pt_prior_attended", "pt_prior_cancel", "pt_prior_late_cancel",
                        "pt_prior_resched", "pt_noshow_rate_smooth", "pt_not_attend_rate_smooth", "pt_appts_last_365d",
                        "pt_noshow_last_365d", "pt_last_status", "pt_noshow_in_last3", "pt_days_since_last_noshow",
                        "pt_is_first_visit", "pt_days_since_last_outcome", "pt_days_since_last_attended", "tenure_days"],
    "Punctuality history": ["pt_prior_late_arrivals", "pt_late_rate_smooth", "pt_avg_late_min"],
    "Past waiting experience": ["pt_days_since_bad_wait", "pt_last_wait_min", "unit_avg_wait_90d"],
    "Relationship with doctor": ["pt_visits_with_this_doctor", "pt_noshows_with_this_doctor"],
    "Reminder habits": ["pt_hist_wa_read_rate", "pt_hist_wa_confirm_rate", "pt_hist_call_connect_rate",
                        "pt_hist_call_unsure_rate", "pt_hist_messages"],
    "Booked far ahead": ["lead_days", "frac_wait_elapsed", "hours_since_booking", "booked_same_day"],
    "Time left before visit": ["hours_to_appt", "snapshot_kind"],
    "Slot timing": ["slot_hour", "slot_dow", "slot_month", "booked_hour"],
    "Travel and distance": ["distance_km", "typical_travel_min", "has_own_vehicle", "is_out_of_town", "travel_x_novehicle", "location_id"],
    "Money on the line": ["payment_mode", "fee_inr", "amount_prepaid_inr", "noshow_fee_policy", "noshow_fee_inr",
                          "free_cancel_window_hours", "is_free_followup", "paid_before_now"],
    "How important the visit is": ["severity_score", "criticality", "disease_stage", "visit_category", "service_id",
                                   "prep_required", "slot_minutes", "reason_group", "has_cancer", "has_ckd"],
    "Type of visit": ["visit_type", "referral_source", "specialty", "reschedule_seq", "rebook_after_noshow"],
    "How the booking was made": ["booking_channel", "booked_by", "usually_booked_by"],
    "Doctor and clinic": ["doc_rating", "doc_years_exp", "seniority_level", "doc_is_visiting", "doc_capacity",
                          "unit_volume_90d", "unit_noshow_rate_90d", "unit_not_attend_rate_90d", "is_overbooked_slot"],
    "Easy to get another slot": ["next_free_slot_days_at_booking"],
    "Other bookings": ["pt_other_active_bookings", "pt_same_day_bookings"],
    "Weather and air": ["fc_rain_mm", "fc_max_temp", "fc_aqi", "fc_heavy_rain", "clim_rain_mm", "clim_max_temp", "clim_aqi"],
    "Festivals and holidays": ["ctx_days_to_festival", "ctx_is_big_festival_day", "ctx_is_public_holiday",
                               "ctx_is_long_weekend", "ctx_is_wedding_season", "ctx_is_exam_season", "ctx_disruption_known"],
    "WhatsApp reminder": ["wa48_sent", "wa48_hours_since_sent", "wa48_read", "wa48_is_whatsapp", "wa48_response", "sms3_sent"],
    "AI confirmation call": ["call24_sent", "call24_hours_since_sent", "call24_connected", "call24_ai_confidence",
                             "call24_response", "any_confirmed", "any_unsure", "any_query_reply"],
    "Patient engagement": ["patient_asked_question", "whatsapp_opt_in", "app_user"],
    "Patient profile": ["age", "gender", "preferred_language", "occupation_type", "payer_type", "chronic_count",
                        "has_diabetes", "has_hypertension", "has_cardiac", "has_mental_health", "is_pregnant"],
}
F2G = {f: g for g, fs in GROUPS.items() for f in fs}


def _fmt(g, r):
    """Short human sentence for a reason group using this appointment's actual values."""
    v = lambda k, d=None: r.get(k, d)
    try:
        if g == "Past attendance":
            n, ns = int(v("pt_prior_appts", 0)), int(v("pt_prior_noshow", 0))
            if n == 0:
                return "First visit, no history yet"
            return f"Missed {ns} of {n} past appointments (last: {str(v('pt_last_status')).replace('_', ' ')})"
        if g == "Punctuality history":
            return f"Usually arrives {v('pt_avg_late_min', 0):+.0f} min vs slot time"
        if g == "Past waiting experience":
            w = v("pt_last_wait_min")
            return f"Waited {w:.0f} min at last visit" if w == w and w is not None else "Doctor's usual waiting time"
        if g == "Relationship with doctor":
            return f"{int(v('pt_visits_with_this_doctor', 0))} earlier visits with this doctor"
        if g == "Reminder habits":
            return f"Confirms about {v('pt_hist_wa_confirm_rate', 0) * 100:.0f}% of WhatsApp reminders"
        if g == "Booked far ahead":
            return f"Booked {v('lead_days', 0):.0f} days in advance"
        if g == "Time left before visit":
            return f"{v('hours_to_appt', 0):.0f} hours to go"
        if g == "Slot timing":
            h = v("slot_hour", 12)
            return f"{['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(v('slot_dow', 0))]} {int(h):02d}:{int((h % 1) * 60):02d} slot"
        if g == "Travel and distance":
            return f"Lives {v('distance_km', 0):.0f} km away ({v('typical_travel_min', 0):.0f} min){', no own vehicle' if not v('has_own_vehicle', 1) else ''}"
        if g == "Money on the line":
            if v("paid_before_now") or v("amount_prepaid_inr", 0) > 0:
                return f"Prepaid Rs {max(v('amount_prepaid_inr', 0), v('fee_inr', 0)):,.0f}"
            if v("is_free_followup"):
                return "Free follow-up, nothing to lose by skipping"
            if v("noshow_fee_policy") == "fixed_fee":
                return f"No-show fee Rs {v('noshow_fee_inr', 0):,.0f}"
            return "Pays at visit, nothing paid yet"
        if g == "How important the visit is":
            return f"{str(v('criticality')).replace('_', ' ').title()} {str(v('visit_category')).replace('_', ' ')}, severity {int(v('severity_score', 0))}/5"
        if g == "Type of visit":
            s = f"{str(v('visit_type')).replace('_', ' ')} visit"
            if v("reschedule_seq", 0) > 0:
                s += f", already rescheduled {int(v('reschedule_seq'))}x"
            return s
        if g == "How the booking was made":
            return f"Booked via {str(v('booking_channel')).replace('_', ' ')} by {v('booked_by')}"
        if g == "Doctor and clinic":
            return f"Doctor rating {v('doc_rating', 0):.1f}, clinic no-show rate {v('unit_noshow_rate_90d', 0) * 100:.0f}%"
        if g == "Easy to get another slot":
            return f"Next free slot with this doctor: {v('next_free_slot_days_at_booking', 0):.0f} days"
        if g == "Other bookings":
            return f"{int(v('pt_other_active_bookings', 0))} other upcoming bookings, {int(v('pt_same_day_bookings', 0))} on the same day"
        if g == "Weather and air":
            if v("fc_rain_mm") == v("fc_rain_mm") and v("fc_rain_mm") is not None:
                return f"Forecast: {v('fc_rain_mm'):.0f} mm rain, {v('fc_max_temp'):.0f} C, AQI {v('fc_aqi'):.0f}"
            return "Seasonal weather for that month"
        if g == "Festivals and holidays":
            return f"{int(v('ctx_days_to_festival', 99))} days from a major festival"
        if g == "WhatsApp reminder":
            resp = str(v("wa48_response"))
            return {"confirmed": "Confirmed on WhatsApp", "not_sent": "WhatsApp reminder not sent yet",
                    "no_response_yet": "WhatsApp reminder " + ("read, no reply" if v("wa48_read") == 1 else "not read"),
                    "query": "Asked a question on WhatsApp"}.get(resp, f"WhatsApp: {resp}")
        if g == "AI confirmation call":
            resp = str(v("call24_response"))
            return {"confirmed": "Confirmed on AI call", "unsure": "Sounded unsure on AI call", "not_sent": "AI call not made yet",
                    "no_response_yet": "AI call not answered" if v("call24_connected") == 0 else "AI call in progress",
                    "no_response": "AI call answered, no clear answer"}.get(resp, f"AI call: {resp}")
        if g == "Patient engagement":
            return "Asked a question about the visit" if v("patient_asked_question") else "Digital engagement level"
        if g == "Patient profile":
            return f"Age {int(v('age', 0))}, {str(v('occupation_type')).replace('_', ' ')}, {str(v('payer_type')).replace('_', ' ')}"
    except Exception:
        pass
    return g


class Scorer:
    def __init__(self, path=MODELS / "champion.joblib"):
        b = joblib.load(path)
        self.model, self.feats, self.temp = b["model"], b["feats"], b["temperature"]
        self.tiers, self.version = b["tiers"], b["version"]
        self.late_q50, self.late_q90 = b.get("late_q50"), b.get("late_q90")
        self.cat_levels = b["cat_levels"]
        self.meta = b

    def _align(self, X):
        X = X[self.feats].copy()
        for c, lv in self.cat_levels.items():
            X[c] = pd.Categorical(X[c].astype(str), categories=lv)
        return X

    def predict_proba(self, X):
        raw = self.model.predict(self._align(X), raw_score=True)
        return softmax(raw / self.temp)

    def score(self, tables, req, explain=True, top_k=3):
        req = req.reset_index(drop=True).copy()
        req["T"] = pd.to_datetime(req["T"]).astype(NS)
        X = build_features(tables, req)
        Xa = self._align(X)
        P = softmax(self.model.predict(Xa, raw_score=True) / self.temp)
        out = pd.DataFrame(P, columns=[f"p_{c}" for c in CLASSES])
        out.insert(0, "appointment_id", req["appointment_id"].values)
        out.insert(1, "scored_at", req["T"].values)
        out["p_show"] = out["p_attended_on_time"] + out["p_attended_late"]
        out["p_slot_wasted"] = out["p_no_show"] + out["p_late_cancel"]
        out["p_late_given_show"] = out["p_attended_late"] / out["p_show"].clip(1e-6)
        out["hours_to_appointment"] = X["hours_to_appt"].values
        if self.late_q50 is not None:
            out["expected_late_minutes"] = self.late_q50.predict(Xa).round(0)
            out["late_minutes_p90"] = self.late_q90.predict(Xa).round(0)
        out["risk_tier"] = np.where(out["p_slot_wasted"] >= self.tiers["high"], "HIGH",
                                    np.where(out["p_slot_wasted"] >= self.tiers["medium"], "MEDIUM", "LOW"))
        out["recommended_action"] = [self.action(r, x) for r, x in zip(out.to_dict("records"), X.to_dict("records"))]
        out["model_version"] = self.version
        if explain:
            contrib = self.model.predict(Xa, pred_contrib=True)
            k = len(self.feats) + 1
            ns = contrib[:, 2 * k: 3 * k - 1]          # no-show class
            ok = contrib[:, 0: k - 1]                  # attended on time class
            c = pd.DataFrame(ns - ok, columns=self.feats)
            gc = c.T.groupby(lambda f: F2G.get(f, "Other")).sum().T
            recs = X.to_dict("records")
            ups, downs = [], []
            for i in range(len(gc)):
                s = gc.iloc[i].sort_values()
                ups.append([dict(factor=g, detail=_fmt(g, recs[i]), impact=round(float(val), 3))
                            for g, val in s[::-1].items() if val > 0.02][:top_k])
                downs.append([dict(factor=g, detail=_fmt(g, recs[i]), impact=round(float(val), 3))
                              for g, val in s.items() if val < -0.02][:2])
            out["raises_risk"] = ups
            out["lowers_risk"] = downs
        return out

    @staticmethod
    def action(r, x):
        h = r["hours_to_appointment"]
        confirmed = x.get("any_confirmed", 0) == 1
        if r["risk_tier"] == "HIGH":
            if confirmed:
                return "Confirmed but high risk: send directions + parking info 3h before; keep on overbooking list"
            if h > 26:
                return "AI call now to confirm; offer an easier slot or teleconsult; resend WhatsApp with one-tap confirm"
            if h > 4:
                return "Front-desk human call today; if no answer, count this slot for overbooking / waitlist"
            return "Treat slot as likely empty: call waitlist patient or allow walk-in"
        if r["risk_tier"] == "MEDIUM":
            if r.get("p_late_given_show", 0) > 0.3:
                return "Extra WhatsApp with confirm button and a traffic-aware 'leave by' time"
            return "Extra WhatsApp reminder with one-tap confirm / reschedule buttons"
        if r.get("p_late_given_show", 0) > 0.35:
            return "Likely late: send 'leave by' reminder with live traffic"
        return "Standard reminders only"


def overbooking_advice(scored: pd.DataFrame, max_overflow_risk=0.10):
    """For one doctor-session: how many extra patients can be booked while keeping overflow risk low."""
    p_show = scored["p_show"].values
    n = len(p_show)
    exp_empty = float(scored["p_slot_wasted"].sum())
    mu, var = p_show.sum(), (p_show * (1 - p_show)).sum()
    avg = p_show.mean() if n else 0.8
    best = 0
    for k in range(0, max(1, n // 3) + 1):
        m, v = mu + k * avg, var + k * avg * (1 - avg)
        z = (n + 0.5 - m) / math.sqrt(max(v, 1e-9))
        p_over = 0.5 * math.erfc(z / math.sqrt(2))
        if p_over <= max_overflow_risk:
            best = k
        else:
            break
    return dict(booked=n, expected_shows=round(mu, 1), expected_empty_slots=round(exp_empty, 1), safe_extra_bookings=best)
