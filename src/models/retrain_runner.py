"""
OV-GeoAI-v3 Safe Model Backup & Background Retrain Orchestrator
===============================================================
Supports two retrain modes triggered from the Dashboard or API:
  - "quick" (~90s): Backup existing models -> snail_sdm -> benchmark --fast -> early_warning
  - "full"  (~8m) : Backup existing models -> snail_sdm -> benchmark (full 10 models)
                    -> early_warning -> generate_research_report -> dissertation_figures --dpi 300

Tracks live status & log tail in `data/ingested/retrain_status.json` & `retrain_live.log`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from src.utils.config import get_project_root, load_paths
from src.utils.policy import load_surveillance_policy


def _status_file() -> Path:
    d = get_project_root() / "data" / "ingested"
    d.mkdir(parents=True, exist_ok=True)
    return d / "retrain_status.json"


def _log_file() -> Path:
    d = get_project_root() / "data" / "ingested"
    d.mkdir(parents=True, exist_ok=True)
    return d / "retrain_live.log"


def backup_current_models() -> str:
    """Snapshot current models/artifacts & models/metrics into models/backups/<timestamp>/."""
    paths = load_paths()["resolved"]
    pol = load_surveillance_policy()["retrain_policy"]
    root = get_project_root()
    b_root = root / pol.get("backup_dir", "models/backups")
    b_root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = b_root / f"backup_{ts}"
    dest.mkdir(parents=True, exist_ok=True)

    for sub_name, src_p in [("artifacts", Path(paths["models_artifacts"])), ("metrics", Path(paths["models_metrics"]))]:
        if src_p.exists():
            shutil.copytree(src_p, dest / sub_name, dirs_exist_ok=True)

    # Prune old backups beyond retention limit
    max_keep = int(pol.get("max_backups_retained", 10))
    existing = sorted([p for p in b_root.iterdir() if p.is_dir() and p.name.startswith("backup_")])
    for old_dir in existing[:-max_keep]:
        shutil.rmtree(old_dir, ignore_errors=True)

    return str(dest)


def get_retrain_status() -> dict[str, Any]:
    sf = _status_file()
    lf = _log_file()
    if not sf.exists():
        return {"state": "IDLE", "mode": None, "pid": None, "log_tail": ""}

    try:
        st = json.loads(sf.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "IDLE", "mode": None, "pid": None, "log_tail": ""}

    # Check if background PID is still alive when state == RUNNING
    if st.get("state") == "RUNNING" and st.get("pid"):
        try:
            os.kill(int(st["pid"]), 0)
        except OSError:
            # Process exited; check final log marker
            txt = lf.read_text(encoding="utf-8", errors="replace") if lf.exists() else ""
            st["state"] = "COMPLETED" if "[RETRAIN_COMPLETE]" in txt else "FINISHED"
            st["finished_at"] = st.get("finished_at") or datetime.now().isoformat(timespec="seconds")
            sf.write_text(json.dumps(st, indent=2), encoding="utf-8")

    log_tail = ""
    if lf.exists():
        lines = lf.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-35:])
    st["log_tail"] = log_tail
    return st


def start_background_retrain(mode: str = "quick") -> dict[str, Any]:
    """Launch Quick (~90s) or Full (~8m) 10-model retrain pipeline in a detached background process."""
    cur = get_retrain_status()
    if cur.get("state") == "RUNNING":
        return {"started": False, "message": "A retrain job is already running.", "status": cur}

    backup_path = backup_current_models()
    root = get_project_root()
    py_exe = sys.executable
    lf = _log_file()
    sf = _status_file()

    bench_cmd = f'"{py_exe}" -m src.models.benchmark --fast' if mode == "quick" else f'"{py_exe}" -m src.models.benchmark'
    steps = [
        f'"{py_exe}" -m src.biology.snail_sdm',
        bench_cmd,
        f'"{py_exe}" -m src.forecast.early_warning',
    ]
    if mode == "full":
        steps += [
            f'"{py_exe}" -m src.reports.generate_research_report',
            f'"{py_exe}" -m src.reports.dissertation_figures --dpi 300',
        ]

    runner_script = (
        "import subprocess, sys\n"
        f"cmds = {steps!r}\n"
        "for c in cmds:\n"
        "    print('>>> RUNNING:', c, flush=True)\n"
        "    rc = subprocess.call(c, shell=True)\n"
        "    if rc != 0:\n"
        "        print(f'[RETRAIN_FAILED] exit={rc}', flush=True)\n"
        "        sys.exit(rc)\n"
        "print('[RETRAIN_COMPLETE] All retrain stages succeeded.', flush=True)\n"
    )

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    log_handle = open(lf, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [py_exe, "-c", runner_script],
        cwd=str(root),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=env,
    )

    status_obj = {
        "state": "RUNNING",
        "mode": mode,
        "pid": proc.pid,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "backup_path": backup_path,
        "steps": steps,
    }
    sf.write_text(json.dumps(status_obj, indent=2), encoding="utf-8")
    return {"started": True, "message": f"Started {mode} retrain (PID {proc.pid})", "status": status_obj}
