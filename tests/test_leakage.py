"""Gold-standard leakage test.

Take the database as it looked at moment C (everything after C removed or blanked).
Features computed for any time T < C must be IDENTICAL whether we use the full
database or the cut-off one. If a single feature differs, it is peeking into the future.

Run: python -m pytest tests/test_leakage.py -q   (from the project folder)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import build_features, load_tables, make_snapshots, truncate_tables  # noqa: E402


def _compare(full, cut):
    bad = []
    for c in full.columns:
        a, b = full[c], cut[c]
        if str(a.dtype) == "category" or a.dtype == object:
            same = (a.astype(str).values == b.astype(str).values)
        else:
            av, bv = a.astype(float).values, b.astype(float).values
            same = np.isclose(av, bv, equal_nan=True, rtol=1e-9, atol=1e-9)
        if not same.all():
            bad.append((c, int((~same).sum())))
    return bad


def test_no_future_information():
    t = load_tables()
    snaps = make_snapshots(t)
    bad_all = []
    for C in ["2025-06-15 10:00", "2026-02-10 18:30", "2026-08-20 08:00"]:
        C = pd.Timestamp(C)
        pool = snaps[(snaps["T"] < C) & (snaps["T"] > C - pd.Timedelta(days=20))]
        req = pool.sample(min(600, len(pool)), random_state=1)[["appointment_id", "T"]]
        full = build_features(t, req)
        cut = build_features(truncate_tables(t, C), req)
        bad = _compare(full, cut)
        print(C, "rows", len(req), "mismatched features:", bad)
        bad_all += bad
    assert not bad_all, f"future information leaks into: {bad_all}"


if __name__ == "__main__":
    test_no_future_information()
    print("PASSED: no feature uses information from the future")
