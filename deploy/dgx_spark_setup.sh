#!/usr/bin/env bash
# ==============================================================================
# OV-GeoAI-v3 Deployment & CUDA Training Setup for Ubuntu Linux / NVIDIA DGX Spark
# Target Hardware: Ubuntu 24.04 LTS · NVIDIA DGX Spark (128GB Unified Memory, 4TB NVMe SSD)
# ==============================================================================
set -euo pipefail

APP_DIR="${OV_GEOAI_DIR:-/opt/OV-GeoAI-v3}"
ENV_NAME="${OV_CONDA_ENV:-ov-geoai}"

echo "=== [1/5] Host & GPU Verification ==="
uname -a
free -h
df -h /
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "WARNING: nvidia-smi not found (CPU fallback will be used)."
fi

echo "=== [2/5] Python Environment & CUDA PyTorch Setup ==="
if ! command -v python3 >/dev/null 2>&1; then
  sudo apt-get update && sudo apt-get install -y python3-venv python3-pip gdal-bin libgdal-dev
fi

cd "${APP_DIR}"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt psutil

echo "=== [3/5] Installing systemd Services (FastAPI :8002 & Streamlit :8502) ==="
sudo tee /etc/systemd/system/ov-geoai-api.service >/dev/null <<EOF
[Unit]
Description=OV-GeoAI-v3 FastAPI Backend & Training Telemetry Console
After=network.target

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
Environment="PYTHONDONTWRITEBYTECODE=1"
ExecStart=${APP_DIR}/.venv/bin/python -m uvicorn src.webapp.backend.main:app --host 0.0.0.0 --port 8002
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/ov-geoai-ui.service >/dev/null <<EOF
[Unit]
Description=OV-GeoAI-v3 Clinical Bio-Surveillance Streamlit Dashboard
After=ov-geoai-api.service

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
Environment="PYTHONDONTWRITEBYTECODE=1"
ExecStart=${APP_DIR}/.venv/bin/python -m streamlit run src/webapp/frontend/app.py --server.address 0.0.0.0 --server.port 8502 --server.headless true
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now ov-geoai-api.service ov-geoai-ui.service

echo "=== [4/5] Verification ==="
sleep 3
curl -fsS http://127.0.0.1:8002/health && echo ""
curl -fsS http://127.0.0.1:8002/api/training/status | head -c 300 && echo ""

echo "=== [5/5] Ready! Access via SSH Tunnel from your workstation: ==="
echo "  ssh -L 8002:127.0.0.1:8002 -L 8502:127.0.0.1:8502 <user>@<dgx-spark-ip>"
echo "  Dashboard        : http://127.0.0.1:8502"
echo "  GIS API Docs     : http://127.0.0.1:8002/docs"
echo "  Terminal Console : http://127.0.0.1:8002/training-console"
