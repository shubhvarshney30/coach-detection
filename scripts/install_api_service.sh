#!/usr/bin/env bash
# Install ATCR API as a systemd service on the Azure VM.
set -euo pipefail

sudo cp deploy/atcr-api.service /etc/systemd/system/atcr-api.service
sudo systemctl daemon-reload
sudo systemctl enable atcr-api
sudo systemctl restart atcr-api
sleep 2
sudo systemctl status atcr-api --no-pager
curl -s http://localhost:8000/health | head -c 500
echo ""
