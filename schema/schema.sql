-- =====================================================================
-- Patient Appointment Attendance AI - Production Data Schema (PostgreSQL)
-- Private multi-specialty hospital, India
--
-- Design rules
--   1. Every fact carries a timestamp, so features can be rebuilt "as of"
--      any moment (no peeking into the future = no data leakage).
--   2. Raw events are append-only. Final outcomes are derived from events.
--   3. Every prediction is logged with its model version, so the model can
--      learn from its own results later (self-learning loop).
-- =====================================================================

-- ---------- 1. MASTER DATA ----------------------------------------------

CREATE TABLE locations (
    location_id          TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    location_type        TEXT CHECK (location_type IN ('main_campus','satellite_clinic','collection_centre','virtual')),
    lat                  NUMERIC(9,6),
    lon                  NUMERIC(9,6),
    parking_score        SMALLINT,              -- 1 (hard) to 5 (easy)
    metro_distance_km    NUMERIC(5,2),
    opened_on            DATE
);

CREATE TABLE patients (
    patient_id           TEXT PRIMARY KEY,      -- hashed UHID, never the raw ID
    registered_at        TIMESTAMP NOT NULL,
    birth_year           SMALLINT,
    gender               TEXT,                  -- M / F / O
    preferred_language   TEXT,                  -- hindi, english, punjabi, bengali, other
    occupation_type      TEXT,                  -- salaried, self_employed, student, homemaker, retired, other
    home_pincode         TEXT,
    distance_km          NUMERIC(6,1),          -- road distance to main campus
    typical_travel_min   SMALLINT,              -- from maps API at normal traffic
    has_own_vehicle      BOOLEAN,
    is_out_of_town       BOOLEAN,               -- different city or state (medical travellers)
    payer_type           TEXT,                  -- self_pay, private_insurance, corporate, cghs_echs, pmjay
    whatsapp_opt_in      BOOLEAN,
    app_user             BOOLEAN,
    preferred_channel    TEXT,                  -- whatsapp, sms, call, app
    has_diabetes         BOOLEAN,
    has_hypertension     BOOLEAN,
    has_cardiac          BOOLEAN,
    has_ckd              BOOLEAN,
    has_cancer           BOOLEAN,
    has_mental_health    BOOLEAN,
    is_pregnant          BOOLEAN,               -- refreshed per episode
    chronic_count        SMALLINT,
    usually_booked_by    TEXT                   -- self, family, corporate_desk
);

CREATE TABLE doctors (
    doctor_id                 TEXT PRIMARY KEY,
    specialty                 TEXT NOT NULL,
    gender                    TEXT,
    years_experience          SMALLINT,
    seniority_level           TEXT,             -- consultant, senior_consultant, director
    is_visiting_consultant    BOOLEAN,          -- comes on fixed days, higher hospital-side cancels
    teleconsult_enabled       BOOLEAN,
    consult_fee_inr           INTEGER,
    daily_capacity            SMALLINT,
    home_location_id          TEXT REFERENCES locations(location_id)
);

-- Ratings change over time, so they live in their own dated table
CREATE TABLE doctor_rating_history (
    doctor_id        TEXT REFERENCES doctors(doctor_id),
    as_of_date       DATE,
    rating           NUMERIC(3,2),              -- 1.00 to 5.00
    rating_count     INTEGER,
    PRIMARY KEY (doctor_id, as_of_date)
);

CREATE TABLE services (
    service_id           TEXT PRIMARY KEY,
    service_name         TEXT,
    department           TEXT,
    visit_category       TEXT CHECK (visit_category IN (
                           'opd_consult','teleconsult','lab_test','imaging','cardiac_test',
                           'endoscopy','day_procedure','dialysis','chemotherapy',
                           'physiotherapy','vaccination','health_checkup','dental')),
    needs_doctor         BOOLEAN,
    prep_required        TEXT,                  -- none, fasting, bowel_prep, full_bladder, stop_medicine
    default_criticality  TEXT,                  -- routine, important, urgent, life_critical
    typical_duration_min SMALLINT,
    base_price_inr       INTEGER
);

-- ---------- 2. CAPACITY / "HOW EASY IS IT TO GET ANOTHER SLOT" ----------

CREATE TABLE doctor_availability_snapshots (
    doctor_id                 TEXT REFERENCES doctors(doctor_id),
    snapshot_ts               TIMESTAMP,
    next_free_slot_days       NUMERIC(5,1),     -- wait for the next open slot
    utilisation_next_7d       NUMERIC(4,3),     -- booked / capacity
    PRIMARY KEY (doctor_id, snapshot_ts)
);

-- ---------- 3. THE APPOINTMENT (one row = one booked slot) ---------------

CREATE TABLE appointments (
    appointment_id            TEXT PRIMARY KEY,
    patient_id                TEXT REFERENCES patients(patient_id),
    doctor_id                 TEXT REFERENCES doctors(doctor_id),      -- NULL for many diagnostics
    service_id                TEXT REFERENCES services(service_id),
    location_id               TEXT REFERENCES locations(location_id),
    booked_at                 TIMESTAMP NOT NULL,
    scheduled_start           TIMESTAMP NOT NULL,
    slot_minutes              SMALLINT,
    booking_channel           TEXT,             -- desk_after_visit, call_centre, website, app, whatsapp_bot, aggregator, referral_desk, walk_in
    booked_by                 TEXT,             -- self, family, corporate_desk, hospital_staff
    visit_type                TEXT,             -- new, follow_up, review_reports, session, procedure, checkup
    referral_source           TEXT,             -- self, internal_doctor, external_doctor, corporate, health_camp
    reason_group              TEXT,             -- ICD-10 chapter or complaint group
    severity_score            SMALLINT,         -- 1 (mild) to 5 (severe), triage at booking
    criticality               TEXT,             -- routine, important, urgent, life_critical
    disease_stage             SMALLINT,         -- 0 = not applicable, else 1 to 5 (CKD, cancer etc.)
    is_free_followup          BOOLEAN,
    parent_appointment_id     TEXT,             -- previous slot if this came from a reschedule / rebook
    reschedule_seq            SMALLINT DEFAULT 0,-- 0 = original, 1 = first reschedule ...
    rebook_after_noshow       BOOLEAN,
    payment_mode              TEXT,             -- prepaid_online, pay_at_visit, insurance_cashless, govt_scheme, corporate_credit
    fee_inr                   INTEGER,
    amount_prepaid_inr        INTEGER,
    noshow_fee_policy         TEXT,             -- none, forfeit_prepaid, fixed_fee
    noshow_fee_inr            INTEGER,
    free_cancel_window_hours  SMALLINT,
    next_free_slot_days_at_booking NUMERIC(5,1),-- copied from availability at booking time
    is_overbooked_slot        BOOLEAN,
    created_by_user           TEXT
);

-- ---------- 4. EVERYTHING THAT HAPPENS TO AN APPOINTMENT -----------------

CREATE TABLE appointment_events (
    event_id                  BIGSERIAL PRIMARY KEY,
    appointment_id            TEXT REFERENCES appointments(appointment_id),
    event_ts                  TIMESTAMP NOT NULL,
    event_type                TEXT NOT NULL,    -- booked, payment_received, reminder_sent, reminder_delivered,
                                                -- reminder_read, patient_confirmed, patient_unsure, patient_query,
                                                -- reschedule_requested, rescheduled, cancel_requested, cancelled,
                                                -- hospital_cancelled, checked_in, consult_started, consult_ended,
                                                -- marked_no_show, noshow_fee_charged, refund_issued, feedback_given
    channel                   TEXT,             -- whatsapp, sms, ai_voice_call, human_call, app, desk, email
    actor                     TEXT,             -- patient, family, hospital, system, ai_agent
    payload                   JSONB             -- reply text, detected intent, confidence, call length, amount ...
);
CREATE INDEX ON appointment_events (appointment_id, event_ts);

-- Every reminder / confirmation touch point, one row per attempt
CREATE TABLE communications (
    comm_id                   BIGSERIAL PRIMARY KEY,
    appointment_id            TEXT REFERENCES appointments(appointment_id),
    purpose                   TEXT,             -- booking_confirmation, reminder_48h, ai_call_24h, sms_3h, recovery_call
    channel                   TEXT,             -- whatsapp, sms, ai_voice_call, human_call
    message_variant           TEXT,             -- for A/B testing message wording
    language                  TEXT,
    sent_at                   TIMESTAMP,
    delivered                 BOOLEAN,
    read_at                   TIMESTAMP,
    call_connected            BOOLEAN,
    call_duration_sec         SMALLINT,
    response                  TEXT,             -- confirmed, cancel, reschedule, unsure, query, no_response
    response_at               TIMESTAMP,
    ai_detected_intent        TEXT,
    ai_intent_confidence      NUMERIC(4,3)
);

CREATE TABLE payments (
    payment_id                BIGSERIAL PRIMARY KEY,
    appointment_id            TEXT REFERENCES appointments(appointment_id),
    payment_ts                TIMESTAMP,
    payment_type              TEXT,             -- prepay, pay_at_visit, noshow_fee, refund
    amount_inr                INTEGER,
    method                    TEXT              -- upi, card, cash, insurer, scheme
);

-- ---------- 5. FINAL OUTCOME (filled after the slot time) ----------------

CREATE TABLE appointment_outcomes (
    appointment_id            TEXT PRIMARY KEY REFERENCES appointments(appointment_id),
    final_status              TEXT,             -- attended_on_time, attended_late, no_show,
                                                -- late_cancel (<24h), cancelled (>=24h), rescheduled, hospital_cancelled
    resolved_at               TIMESTAMP,        -- when the outcome became known
    cancel_ts                 TIMESTAMP,
    cancel_hours_before       NUMERIC(7,1),
    cancel_reason             TEXT,
    cancel_initiated_by       TEXT,             -- patient, family, hospital
    reschedule_request_ts     TIMESTAMP,
    reschedule_hours_before   NUMERIC(7,1),
    new_appointment_id        TEXT,
    times_rescheduled_total   SMALLINT,         -- across the whole chain
    check_in_ts               TIMESTAMP,
    late_minutes              SMALLINT,         -- negative = came early
    wait_minutes              SMALLINT,         -- check-in to doctor
    consult_duration_min      SMALLINT,
    left_without_seen         BOOLEAN,
    noshow_fee_charged_inr    INTEGER,
    patient_feedback_score    SMALLINT          -- 1 to 5, optional
);

-- ---------- 6. OUTSIDE WORLD --------------------------------------------

CREATE TABLE context_daily (
    date                      DATE,
    city                      TEXT,
    rain_mm                   NUMERIC(6,1),
    max_temp_c                NUMERIC(4,1),
    min_temp_c                NUMERIC(4,1),
    aqi                       SMALLINT,
    humidity_pct              SMALLINT,
    pressure_hpa              NUMERIC(6,1),
    is_public_holiday         BOOLEAN,
    festival_name             TEXT,
    days_to_nearest_festival  SMALLINT,
    is_long_weekend           BOOLEAN,
    is_wedding_season         BOOLEAN,
    school_exam_season        BOOLEAN,
    local_disruption          TEXT,             -- strike, bandh, waterlogging_alert, election, marathon ...
    PRIMARY KEY (date, city)
);

CREATE TABLE weather_forecasts (
    issued_on                 DATE,
    target_date               DATE,
    city                      TEXT,
    rain_mm_fc                NUMERIC(6,1),
    max_temp_c_fc             NUMERIC(4,1),
    aqi_fc                    SMALLINT,
    PRIMARY KEY (issued_on, target_date, city)
);

-- ---------- 7. SELF-LEARNING LOOP ---------------------------------------

CREATE TABLE prediction_log (
    prediction_id             BIGSERIAL PRIMARY KEY,
    appointment_id            TEXT REFERENCES appointments(appointment_id),
    scored_at                 TIMESTAMP,
    hours_to_appointment      NUMERIC(7,1),
    model_version             TEXT,
    p_attended_on_time        NUMERIC(5,4),
    p_attended_late           NUMERIC(5,4),
    p_no_show                 NUMERIC(5,4),
    p_late_cancel             NUMERIC(5,4),
    p_cancelled               NUMERIC(5,4),
    p_rescheduled             NUMERIC(5,4),
    p_slot_wasted             NUMERIC(5,4),     -- no_show + late_cancel
    expected_late_minutes     NUMERIC(5,1),
    risk_tier                 TEXT,
    top_reasons               JSONB,
    action_taken              TEXT,             -- none, extra_whatsapp, ai_call, human_call, overbook, offer_teleconsult
    action_ts                 TIMESTAMP
);

CREATE TABLE model_registry (
    model_version             TEXT PRIMARY KEY,
    trained_at                TIMESTAMP,
    train_from                DATE,
    train_to                  DATE,
    metrics                   JSONB,
    status                    TEXT              -- challenger, champion, retired
);
