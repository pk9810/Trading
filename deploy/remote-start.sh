#!/usr/bin/env bash
set -Eeuo pipefail

cd /opt/ai-trader/app/deploy
COMPOSE=(docker compose --env-file ../.env -f compose.yaml)
health_file=$(mktemp /tmp/ai-trader-health.XXXXXX.json)
trap 'rm -f "$health_file"' EXIT
start_worker=${AI_TRADER_START_WORKER:-true}
if [[ $start_worker != true && $start_worker != false ]]; then
  echo "AI_TRADER_START_WORKER must be true or false" >&2
  exit 2
fi

# A maintenance deployment stops trading before the build. Normal deployments
# keep the old worker running until the new revision passes every smoke check.
if [[ $start_worker == false ]]; then
  sudo -n systemctl disable ai-trader.service
  "${COMPOSE[@]}" stop worker
fi

# Build while the existing worker continues monitoring during normal deploys.
# The new worker is not started until all read-only smoke checks have succeeded.
"${COMPOSE[@]}" build worker web
"${COMPOSE[@]}" up -d postgres redis
"${COMPOSE[@]}" up -d --no-build web

healthy=false
for _attempt in {1..30}; do
  if curl -fsS http://127.0.0.1:8000/health > "$health_file"; then
    healthy=true
    break
  fi
  sleep 2
done
if [[ $healthy != true ]]; then
  "${COMPOSE[@]}" logs --tail=100 web postgres redis
  echo "Web health endpoint did not become ready" >&2
  exit 1
fi
python3 -c 'import json, sys; data=json.load(open(sys.argv[1])); assert data.get("mode") == "paper", data; assert data.get("execution_mode") == "shadow", data; assert data.get("order_submission_enabled") is False, data' "$health_file"
rm -f "$health_file"

# Make minimal streaming and non-streaming structured completions per distinct
# configured model, then read GET /v2/account. No order is placed; provider
# usage charges may apply. The structured check must pass before worker replacement.
"${COMPOSE[@]}" run --rm --no-deps worker python scripts/smoke-deployment.py
if [[ $start_worker == true ]]; then
  "${COMPOSE[@]}" up -d --no-build --force-recreate --scale worker=1 worker
fi

worker_count=$("${COMPOSE[@]}" ps --status running -q worker | wc -l)
expected_workers=1
[[ $start_worker == true ]] || expected_workers=0
if [[ $worker_count -ne $expected_workers ]]; then
  echo "Expected $expected_workers running worker(s), found $worker_count" >&2
  exit 1
fi

if [[ $start_worker == true ]]; then
  sudo -n systemctl enable ai-trader.service
else
  sudo -n systemctl disable ai-trader.service
fi
sudo -n systemctl enable --now ai-trader-backup.timer

# Verify the complete backup path, including the bucket-scoped B2 credential.
sudo -n systemctl start ai-trader-backup.service

"${COMPOSE[@]}" ps
printf 'Paper deployment healthy on %s\n' "$(hostname)"
