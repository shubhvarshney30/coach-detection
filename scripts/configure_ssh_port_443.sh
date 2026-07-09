#!/usr/bin/env bash
# Move SSH to port 443 (for networks that block port 22).
# Keeps port 22 as fallback. Requires Azure NSG inbound rule for TCP 443.
set -euo pipefail

sudo mkdir -p /etc/ssh/sshd_config.d
printf 'Port 22\nPort 443\n' | sudo tee /etc/ssh/sshd_config.d/ports.conf >/dev/null

# Ubuntu socket activation pins ssh to :22 — disable it so sshd_config ports apply
sudo systemctl disable --now ssh.socket
sudo systemctl enable ssh.service
sudo sshd -t
sudo systemctl restart ssh.service

sleep 2
echo "=== sshd listeners ==="
sudo ss -tlnp | grep sshd

echo ""
echo "Add Azure NSG inbound rule: TCP 443, then connect:"
echo "  ssh -p 443 -i your_key.pem azureuser@YOUR_VM_IP"
