"""Builds reports/report.html: results, model journey, live day sheet, data blueprint."""
import csv
import json
import math


def clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o

from config import MODELS, REPORTS, ROOT

R = json.loads((REPORTS / "report_data.json").read_text())
DS = json.loads((REPORTS / "sample_day_sheet.json").read_text())
DD = list(csv.DictReader(open(ROOT / "schema" / "data_dictionary.csv")))

keep = ["appointment_id", "scheduled_start", "doctor_id", "service_id", "p_show", "p_slot_wasted", "p_no_show", "p_late_cancel",
        "p_rescheduled", "p_cancelled", "p_attended_late", "expected_late_minutes", "risk_tier", "recommended_action", "raises_risk", "lowers_risk"]
appts = [{k: a.get(k) for k in keep} for a in DS["appointments"]]
payload = dict(R=R, day=dict(date=DS["date"], as_of=DS["as_of"], sessions=DS["sessions"], appts=appts), dd=DD)
html = (ROOT / "src" / "report_template.html").read_text().replace("__DATA__", json.dumps(clean(payload), default=float, allow_nan=False).replace("</", "<\\/"))
(REPORTS / "report.html").write_text(html)
print("report.html", len(html) // 1024, "KB")
