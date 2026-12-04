"""Real-time scoring API.

Run:  uvicorn api:app --host 0.0.0.0 --port 8000   (from the src folder)

In production the tables come from the hospital database (HIS / EMR / CRM / call-bot logs).
Here they are loaded from the parquet files, and new events or outcomes posted to the API are
added in memory and written to data/feedback/ so the monthly retraining job can learn from them.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import DATA
from features import NS, load_tables
from predict import Scorer, overbooking_advice

app = FastAPI(title="Appointment Attendance AI", version="1.0")
TABLES = load_tables()
SCORER = Scorer()
FEEDBACK = DATA / "feedback"
FEEDBACK.mkdir(exist_ok=True)


def _subset(t, appointment_ids, as_of):
    """Keep only rows needed for these appointments so live scoring is fast."""
    a = t["appointments"]
    target = a[a["appointment_id"].isin(appointment_ids)]
    if target.empty:
        raise HTTPException(404, "appointment not found")
    pats = set(target["patient_id"])
    units = set(target["doctor_id"].dropna()) | set(target["service_id"] + "@" + target["location_id"])
    unit_col = a["doctor_id"].fillna(a["service_id"] + "@" + a["location_id"])
    recent = a["scheduled_start"] >= pd.Timestamp(as_of) - pd.Timedelta(days=100)
    keep = a[a["patient_id"].isin(pats) | (unit_col.isin(units) & recent)]
    ids = set(keep["appointment_id"])
    s = dict(t)
    s["appointments"] = keep
    for k in ["appointment_outcomes", "communications", "appointment_events", "payments"]:
        s[k] = t[k][t[k]["appointment_id"].isin(ids)]
    return s


def _score(ids, as_of, explain=True):
    as_of = pd.Timestamp(as_of or datetime.now())
    sub = _subset(TABLES, ids, as_of)
    req = pd.DataFrame({"appointment_id": ids, "T": as_of})
    sched = sub["appointments"].set_index("appointment_id")["scheduled_start"]
    late = [i for i in ids if sched[i] <= as_of]
    if late:
        raise HTTPException(400, f"slot time already passed for {late[:3]}")
    out = SCORER.score(sub, req, explain=explain)
    return out


class ScoreRequest(BaseModel):
    appointment_id: str
    as_of: Optional[datetime] = None


class BatchRequest(BaseModel):
    appointment_ids: List[str]
    as_of: Optional[datetime] = None


class CommEvent(BaseModel):
    appointment_id: str
    purpose: str            # reminder_48h, ai_call_24h, sms_3h ...
    channel: str            # whatsapp, sms, ai_voice_call, human_call
    sent_at: datetime
    delivered: bool = True
    read_at: Optional[datetime] = None
    call_connected: Optional[bool] = None
    response: str = "no_response"   # confirmed, cancel, reschedule, unsure, query, no_response
    response_at: Optional[datetime] = None
    ai_intent_confidence: Optional[float] = None


class Outcome(BaseModel):
    appointment_id: str
    final_status: str       # attended_on_time, attended_late, no_show, late_cancel, cancelled, rescheduled, hospital_cancelled
    resolved_at: datetime
    late_minutes: Optional[int] = None
    wait_minutes: Optional[int] = None
    cancel_ts: Optional[datetime] = None
    reschedule_request_ts: Optional[datetime] = None


def _jsonable(df):
    df = df.copy()
    for c in df.columns:
        if str(df[c].dtype).startswith("datetime"):
            df[c] = df[c].astype(str)
    df = df.round(4).astype(object)
    return df.where(pd.notna(df), None).to_dict("records")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": SCORER.version, "appointments_loaded": len(TABLES["appointments"])}


@app.get("/model")
def model_info():
    m = SCORER.meta
    return {"version": m["version"], "trained_on": m.get("trained_on"), "risk_tiers": m["tiers"],
            "test_metrics": {k: v for k, v in m["metrics"].items() if not isinstance(v, dict)}}


@app.post("/score")
def score(r: ScoreRequest):
    return _jsonable(_score([r.appointment_id], r.as_of))[0]


@app.post("/score/batch")
def score_batch(r: BatchRequest):
    return _jsonable(_score(r.appointment_ids, r.as_of, explain=len(r.appointment_ids) <= 200))


@app.get("/day-sheet")
def day_sheet(date: str, as_of: Optional[datetime] = None, doctor_id: Optional[str] = None, location_id: Optional[str] = None):
    """All active appointments for a day, scored, grouped by doctor session with overbooking advice."""
    as_of = pd.Timestamp(as_of or pd.Timestamp(date) - pd.Timedelta(hours=16))
    a = TABLES["appointments"]
    o = TABLES["appointment_outcomes"]
    day = a[(a["scheduled_start"].dt.normalize() == pd.Timestamp(date)) & (a["booked_at"] <= as_of) & (a["scheduled_start"] > as_of)]
    gone = o[(o["resolved_at"] <= as_of) & o["final_status"].isin(["cancelled", "late_cancel", "rescheduled", "hospital_cancelled"])]
    day = day[~day["appointment_id"].isin(gone["appointment_id"])]
    if doctor_id:
        day = day[day["doctor_id"] == doctor_id]
    if location_id:
        day = day[day["location_id"] == location_id]
    if day.empty:
        return {"date": date, "sessions": [], "appointments": []}
    sc = _score(list(day["appointment_id"]), as_of, explain=len(day) <= 1000)
    sc = sc.merge(day[["appointment_id", "doctor_id", "service_id", "scheduled_start", "patient_id"]], on="appointment_id")
    sc["session"] = sc["doctor_id"].fillna(sc["service_id"]) + " " + sc["scheduled_start"].dt.hour.map(lambda h: "AM" if h < 14 else "PM")
    sessions = [dict(session=k, **overbooking_advice(g)) for k, g in sc.groupby("session")]
    return {"date": date, "as_of": str(as_of), "sessions": sessions,
            "appointments": _jsonable(sc.sort_values("p_slot_wasted", ascending=False))}


@app.post("/events/communication")
def add_comm(e: CommEvent):
    """Record a reminder / call result. The next /score call uses it immediately."""
    row = {c: None for c in TABLES["communications"].columns}
    row.update(e.model_dump())
    row["message_variant"] = "live"
    df = pd.DataFrame([row])
    for c in ["sent_at", "read_at", "response_at"]:
        df[c] = pd.to_datetime(df[c]).astype(NS)
    TABLES["communications"] = pd.concat([TABLES["communications"], df], ignore_index=True)
    df.to_parquet(FEEDBACK / f"comm_{datetime.now():%Y%m%d%H%M%S%f}.parquet", index=False)
    return {"stored": True}


@app.post("/outcomes")
def add_outcome(x: Outcome):
    """Record what really happened after the slot. Feeds the self-learning loop."""
    row = {c: None for c in TABLES["appointment_outcomes"].columns}
    row.update(x.model_dump())
    df = pd.DataFrame([row])
    for c in ["resolved_at", "cancel_ts", "reschedule_request_ts"]:
        df[c] = pd.to_datetime(df[c]).astype(NS)
    o = TABLES["appointment_outcomes"]
    TABLES["appointment_outcomes"] = pd.concat([o[o["appointment_id"] != x.appointment_id], df], ignore_index=True)
    df.to_parquet(FEEDBACK / f"outcome_{datetime.now():%Y%m%d%H%M%S%f}.parquet", index=False)
    return {"stored": True, "note": "Will be used at the next scheduled retraining."}
