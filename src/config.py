"""Shared settings and catalogs for the hospital simulator and the model.

The numbers here are the "hidden truth" of the synthetic hospital. They are
set from published studies (lead time, prior no-show, telehealth, prepayment,
reminders, weather) and tuned so the overall mix of outcomes looks like an
Indian private multi-specialty hospital.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SEED = 42
SIM_START = pd.Timestamp("2024-04-01")
SIM_END = pd.Timestamp("2026-09-30 23:59")
import os
N_PATIENTS = int(os.environ.get("N_PATIENTS", 42000))
CITY = "Gurugram"

# Final outcome classes the model predicts (hospital-side cancels are excluded)
CLASSES = ["attended_on_time", "attended_late", "no_show",
           "late_cancel", "cancelled", "rescheduled"]

LOCATIONS = [
    # id, name, type, lat, lon, parking, metro_km, opened
    ("LOC_MAIN", "Main Campus, Sector 44", "main_campus", 28.4506, 77.0725, 3, 1.2, "2010-01-01"),
    ("LOC_S56", "Satellite Clinic, Sector 56", "satellite_clinic", 28.4211, 77.1003, 4, 3.5, "2018-06-01"),
    ("LOC_S82", "Satellite Clinic, Sector 82", "satellite_clinic", 28.3890, 76.9650, 5, 9.0, "2026-01-05"),
    ("LOC_VIRTUAL", "Teleconsult", "virtual", None, None, None, None, "2020-04-01"),
]

# specialty -> (true base effect on disruption, share of consult demand, fee range, follow-up days)
SPECIALTIES = {
    "General Medicine":   (0.00, 0.14, (800, 1200), 7),
    "Cardiology":         (-0.20, 0.08, (1200, 2200), 30),
    "Orthopedics":        (0.10, 0.09, (1000, 1800), 14),
    "Obstetrics & Gynecology": (-0.15, 0.08, (1000, 1800), 28),
    "Pediatrics":         (0.10, 0.07, (900, 1500), 14),
    "Dermatology":        (0.35, 0.06, (900, 1600), 21),
    "ENT":                (0.15, 0.05, (900, 1500), 10),
    "Ophthalmology":      (0.05, 0.05, (900, 1500), 30),
    "Psychiatry":         (0.60, 0.03, (1200, 2000), 21),
    "Endocrinology":      (-0.05, 0.05, (1200, 2000), 90),
    "Gastroenterology":   (0.05, 0.05, (1200, 2000), 21),
    "Neurology":          (-0.05, 0.04, (1300, 2200), 30),
    "Nephrology":         (-0.20, 0.03, (1300, 2200), 30),
    "Medical Oncology":   (-0.60, 0.03, (1500, 2500), 21),
    "Pulmonology":        (0.10, 0.04, (1000, 1800), 21),
    "Urology":            (0.00, 0.04, (1100, 1900), 21),
    "Dental":             (0.30, 0.04, (600, 1200), 7),
    "Dietetics":          (0.55, 0.03, (600, 900), 30),
}

# service_id, name, department, category, needs_doctor, prep, criticality, duration, price, true base effect
SERVICES = [
    ("SV_OPD", "OPD Consultation", "Clinical", "opd_consult", True, "none", "routine", 15, 1200, 0.00),
    ("SV_TELE", "Video Teleconsult", "Clinical", "teleconsult", True, "none", "routine", 15, 900, -0.55),
    ("SV_LAB", "Blood Tests (fasting)", "Laboratory", "lab_test", False, "fasting", "routine", 10, 1500, 0.20),
    ("SV_XRAY", "X-Ray", "Radiology", "imaging", False, "none", "routine", 10, 600, 0.10),
    ("SV_USG", "Ultrasound", "Radiology", "imaging", False, "full_bladder", "routine", 20, 1800, 0.05),
    ("SV_CT", "CT Scan", "Radiology", "imaging", False, "fasting", "important", 20, 4500, -0.10),
    ("SV_MRI", "MRI", "Radiology", "imaging", False, "none", "important", 45, 8000, 0.00),
    ("SV_ECHO", "Echo / TMT", "Cardiology Lab", "cardiac_test", False, "none", "important", 30, 2500, -0.10),
    ("SV_ENDO", "Endoscopy / Colonoscopy", "Gastro Suite", "endoscopy", False, "bowel_prep", "important", 45, 9000, 0.20),
    ("SV_DAYCARE", "Day-care Procedure", "Day Surgery", "day_procedure", True, "fasting", "urgent", 120, 45000, -0.80),
    ("SV_DIALYSIS", "Dialysis Session", "Nephrology", "dialysis", False, "none", "life_critical", 240, 3500, -2.00),
    ("SV_CHEMO", "Chemotherapy Session", "Oncology Daycare", "chemotherapy", False, "none", "life_critical", 180, 30000, -1.80),
    ("SV_PHYSIO", "Physiotherapy Session", "Rehab", "physiotherapy", False, "none", "routine", 45, 800, 0.40),
    ("SV_VACC", "Vaccination", "Preventive", "vaccination", False, "none", "routine", 10, 1500, -0.10),
    ("SV_CHECKUP", "Health Check-up Package", "Preventive", "health_checkup", False, "fasting", "routine", 180, 6000, 0.15),
    ("SV_DENTAL", "Dental Procedure", "Dental", "dental", True, "none", "routine", 45, 3500, 0.30),
]

# Festival and holiday dates (approximate, for simulation)
FESTIVALS = {
    "2024-04-11": "Eid al-Fitr", "2024-04-17": "Ram Navami", "2024-06-17": "Eid al-Adha",
    "2024-08-15": "Independence Day", "2024-08-19": "Raksha Bandhan", "2024-08-26": "Janmashtami",
    "2024-10-02": "Gandhi Jayanti", "2024-10-12": "Dussehra", "2024-10-20": "Karva Chauth",
    "2024-11-01": "Diwali", "2024-11-02": "Govardhan Puja", "2024-11-03": "Bhai Dooj",
    "2024-11-07": "Chhath", "2024-11-15": "Guru Nanak Jayanti", "2024-12-25": "Christmas",
    "2025-01-01": "New Year", "2025-01-13": "Lohri", "2025-01-26": "Republic Day",
    "2025-03-14": "Holi", "2025-03-31": "Eid al-Fitr", "2025-04-06": "Ram Navami",
    "2025-06-07": "Eid al-Adha", "2025-08-09": "Raksha Bandhan", "2025-08-15": "Independence Day",
    "2025-08-16": "Janmashtami", "2025-10-02": "Dussehra", "2025-10-10": "Karva Chauth",
    "2025-10-20": "Diwali", "2025-10-21": "Govardhan Puja", "2025-10-23": "Bhai Dooj",
    "2025-10-28": "Chhath", "2025-11-05": "Guru Nanak Jayanti", "2025-12-25": "Christmas",
    "2026-01-01": "New Year", "2026-01-13": "Lohri", "2026-01-26": "Republic Day",
    "2026-03-04": "Holi", "2026-03-20": "Eid al-Fitr", "2026-03-26": "Ram Navami",
    "2026-05-27": "Eid al-Adha", "2026-08-15": "Independence Day", "2026-08-28": "Raksha Bandhan",
    "2026-09-04": "Janmashtami",
}
BIG_FESTIVALS = {"Diwali", "Holi", "Eid al-Fitr", "Eid al-Adha", "Raksha Bandhan", "Chhath",
                 "Dussehra", "Bhai Dooj", "Govardhan Puja", "New Year", "Christmas"}
