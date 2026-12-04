"""Builds app/console.html: the 4-screen staff console, fed by reports/app_data.json
(all numbers computed by the real trained model, see src/export_app_data.py).

  python build_app.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
payload = json.loads((ROOT / "reports" / "app_data.json").read_text())
tpl = (ROOT / "app" / "app_template.html").read_text()
html = tpl.replace("__DATA__", json.dumps(payload, default=str).replace("</", "<\\/"))
out = ROOT / "app" / "console.html"
out.write_text(html)
print("console.html", len(html) // 1024, "KB")
