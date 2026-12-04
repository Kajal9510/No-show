# Appointment Attendance AI

Predicts, in real time, what will happen to a booked hospital appointment:

| Output | Meaning |
|---|---|
| `p_attended_on_time` | comes, within 15 min of slot |
| `p_attended_late` | comes, more than 15 min late |
| `p_no_show` | does not come, does not tell |
| `p_late_cancel` | cancels less than 24h before |
| `p_cancelled` | cancels 24h or more before |
| `p_rescheduled` | moves the visit |
| `p_show`, `p_slot_wasted` | handy totals (wasted = no-show + late cancel) |
| `expected_late_minutes`, `late_minutes_p90` | how late, if they come |
| `risk_tier`, `recommended_action`, `raises_risk`, `lowers_risk` | what staff should do and why |

The score changes as time passes and as the patient reacts (reads WhatsApp, answers the AI call, pays, asks a question).

## Folder map

```
schema/schema.sql            15-table production schema (PostgreSQL)
schema/data_dictionary.csv   every column, meaning, when it becomes known
src/config.py                settings and catalogs
src/simulate.py              synthetic hospital (replace with real data)
src/features.py              ONE point-in-time feature pipeline for training and live scoring
src/modeling.py              splits, metrics, calibration, iteration log
src/experiments.py           iterations 1 to 9
src/tune.py                  iteration 10 (Optuna)
src/train_final.py           iterations 10 to 12, champion model + production refit
src/exp_extra.py             iterations 13, 13b, 14
src/selflearn_sim.py         iteration 17 (self-learning back-test)
src/analyze.py               iterations 16, 18 (fairness, business impact)
src/predict.py               Scorer: probabilities, reasons, tier, action, overbooking advice
src/api.py                   FastAPI service
src/retrain.py               monthly self-learning job (champion vs challenger)
src/export_app_data.py       scores real examples for the staff console (dashboard, booking, intervention, analytics)
tests/test_leakage.py        proves no feature uses future information
models/champion.joblib       production model
reports/iterations.json      every build-test-rethink cycle with metrics and decisions
app/app_template.html        the 4-screen staff console (source)
app/build_app.py             bakes reports/app_data.json into app/console.html
app/console.html             the built console, every number computed by the real model
```

## The staff console (4 screens, one file)

`app/console.html` is the dashboard, booking form, intervention manager and analytics view described in the
brief, built as a single self-contained web page (no server needed to view it). Every number in it was
computed by the real trained model, not invented: `src/export_app_data.py` scores a live day-sheet, five
real patient archetypes, and one real before/after intervention, and reuses the real fairness and
business-impact numbers from `reports/report_data.json`.

```bash
cd src && python export_app_data.py     # ~8 min, scores real examples into reports/app_data.json
cd ../app && python build_app.py        # bakes that into app/console.html, open it in any browser
```

The booking screen shows real archetypes rather than a slider you can drag, because the model itself only
runs in Python: to make every field live, point the console's JavaScript at `POST /score` from `src/api.py`
(it already returns the same `raises_risk`/`lowers_risk`/`recommended_action` fields the console renders)
and swap the "pick an example" selector for the real form fields.

## Run it

```bash
pip install pandas numpy scikit-learn lightgbm pyarrow fastapi uvicorn optuna scipy
cd src
python simulate.py        # 2 min, makes data/*.parquet  (skip when you have real data)
python features.py        # 1.5 min, training rows
python tune.py            # optional, 35 min
python train_final.py     # trains, tests, saves models/champion.joblib
uvicorn api:app --port 8000
```

Example calls:

```bash
curl localhost:8000/health
curl -X POST localhost:8000/score -H 'content-type: application/json' \
     -d '{"appointment_id":"A0117703","as_of":"2026-08-20T09:00:00"}'
curl "localhost:8000/day-sheet?date=2026-09-15&as_of=2026-09-14T16:00:00"
```

Record what happened (this is what makes it self-learning):

```bash
curl -X POST localhost:8000/events/communication -H 'content-type: application/json' -d '{
  "appointment_id":"A0117703","purpose":"ai_call_24h","channel":"ai_voice_call",
  "sent_at":"2026-08-20T17:40:00","call_connected":true,"response":"unsure",
  "response_at":"2026-08-20T17:41:10","ai_intent_confidence":0.62}'

curl -X POST localhost:8000/outcomes -H 'content-type: application/json' -d '{
  "appointment_id":"A0117703","final_status":"attended_late","resolved_at":"2026-08-21T19:05:00","late_minutes":20}'
```

Monthly job (cron `0 2 1 * *`):

```bash
python -m pytest ../tests -q && python retrain.py --as-of $(date +%F)
```

The job trains a challenger on everything known, compares it with the champion on the latest 4 weeks,
checks drift (PSI) and fairness, and promotes only if it is better. Every decision is saved in `reports/`.

## Moving to real data

1. Map your HIS / EMR / CRM / WhatsApp-bot / call-bot tables to `schema/schema.sql`.
   The most important fields: `booked_at`, `scheduled_start`, every reminder with timestamps, and `appointment_outcomes`.
2. Export them as parquet with the same table names into `data/` (or change `load_tables`).
3. Run `tests/test_leakage.py`, then `train_final.py`. Expect different numbers: the simulator only mimics published patterns.
4. Start in shadow mode for 4 to 6 weeks (score, log to `prediction_log`, take no action), then compare with reality before acting.

## Honest limits

* Trained on synthetic data. It proves the pipeline works end to end; real accuracy is only known after real outcomes flow in.
* The system learns from outcomes, but actions it triggers (extra calls, overbooking) change outcomes too. Keep a small random
  control group (for example 5% get standard reminders only) so the effect of actions can be measured and the model is not fooled.
* Use it to decide who gets extra help and how many extra patients to book, never to deny care.
