"""
Streamlit Community Cloud Root Entrypoint for OV-GeoAI-v3.
Delegates cleanly to `src/webapp/frontend/app.py`.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "src" / "webapp" / "frontend" / "app.py"), run_name="__main__")
