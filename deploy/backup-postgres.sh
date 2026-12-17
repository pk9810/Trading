#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

APP_DIR=/opt/ai-trader/app
BACKUP_DIR=/opt/ai-trader/backups
# The root-owned file is installed by cloud-init, not shipped in this repository.
# shellcheck source=/dev/null
source /etc/ai-trader/backup.env

: "${BACKUP_BUCKET:?BACKUP_BUCKET is required}"
: "${OCI_CLI:?OCI_CLI is required}"
BACKUP_PREFIX=${BACKUP_PREFIX:-postgres}

cd "$APP_DIR/deploy"
COMPOSE=(docker compose --env-file ../.env -f compose.yaml)

install -d -m 0700 "$BACKUP_DIR"
timestamp=$(date -u +%Y%m%dT%H%M%SZ)
filename="ai-trader-$timestamp.sql.gz"
temporary="$BACKUP_DIR/.$filename.tmp"
destination="$BACKUP_DIR/$filename"
trap 'rm -f "$temporary"' EXIT

"${COMPOSE[@]}" exec -T postgres pg_dump \
  --username=ai_trader \
  --dbname=ai_trader \
  --clean \
  --if-exists | gzip > "$temporary"
gzip -t "$temporary"
mv "$temporary" "$destination"

namespace=$("$OCI_CLI" --auth instance_principal os ns get \
  --query 'data.value || data' --raw-output)
"$OCI_CLI" --auth instance_principal os object put \
  --namespace "$namespace" \
  --bucket-name "$BACKUP_BUCKET" \
  --name "$BACKUP_PREFIX/$filename" \
  --file "$destination" \
  --no-overwrite

# Keep recent local recovery copies and older off-VM copies until OCI lifecycle expiry.
find "$BACKUP_DIR" -maxdepth 1 -type f -name 'ai-trader-*.sql.gz' -mtime +7 -delete
printf 'Uploaded PostgreSQL backup %s to bucket %s\n' "$BACKUP_PREFIX/$filename" "$BACKUP_BUCKET"
