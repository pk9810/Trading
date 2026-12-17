#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

if [[ $EUID -ne 0 ]]; then
  echo "Run this recovery command with sudo -n so boot recovery can be controlled safely." >&2
  exit 2
fi
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /opt/ai-trader/backups/ai-trader-TIMESTAMP.sql.gz" >&2
  exit 2
fi
if [[ ${RESTORE_CONFIRM:-} != "ai_trader" ]]; then
  echo "Refusing restore. Set RESTORE_CONFIRM=ai_trader after verifying the backup and downtime." >&2
  exit 2
fi

archive=$1
[[ -f "$archive" ]] || { echo "Backup not found: $archive" >&2; exit 1; }
gzip -t "$archive"

cd /opt/ai-trader/app/deploy
COMPOSE=(docker compose --env-file ../.env -f compose.yaml)

restart_web() {
  "${COMPOSE[@]}" up -d web
}
trap restart_web EXIT
# Do not let a reboot resume trading before broker/database reconciliation.
systemctl disable ai-trader.service
"${COMPOSE[@]}" stop worker web

# The backup contains CLEAN/IF EXISTS statements. Restoring interrupts monitoring;
# perform it only during a planned paper-trading maintenance window.
gzip -dc "$archive" | "${COMPOSE[@]}" exec -T postgres psql \
  --username=ai_trader \
  --dbname=ai_trader \
  --set=ON_ERROR_STOP=1 \
  --single-transaction

printf 'Restored %s. Web will restart; worker remains STOPPED pending broker reconciliation.\n' "$archive"
