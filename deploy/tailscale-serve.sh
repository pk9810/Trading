#!/usr/bin/env bash
set -Eeuo pipefail

# tailscaled.service reports active before the node leaves NoState. Retry the
# tailnet-only Serve configuration until the control plane is ready at boot.
for attempt in {1..60}; do
  if tailscale serve --bg --https=443 http://127.0.0.1:8000; then
    tailscale serve status
    exit 0
  fi
  sleep 2
done

echo 'Tailscale Serve did not become ready within 120 seconds' >&2
exit 1
