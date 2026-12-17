#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

APP_DIR=/opt/ai-trader/app
BACKUP_DIR=/opt/ai-trader/backups
# The root-owned file is delivered by the approved deployment, not shipped in Git.
# shellcheck source=/dev/null
source /etc/ai-trader/backup.env

: "${BACKUP_BUCKET:?BACKUP_BUCKET is required}"
: "${BACKUP_PREFIX:?BACKUP_PREFIX is required}"
: "${B2_APPLICATION_KEY_ID:?B2_APPLICATION_KEY_ID is required}"
: "${B2_APPLICATION_KEY:?B2_APPLICATION_KEY is required}"
: "${B2_ENDPOINT:?B2_ENDPOINT is required}"
: "${B2_REGION:?B2_REGION is required}"
: "${AWS_CLI:?AWS_CLI is required}"

if [[ ! $BACKUP_BUCKET =~ ^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$ ]] || \
  [[ ! $BACKUP_PREFIX =~ ^[a-z0-9][a-z0-9/-]{0,100}$ ]] || \
  [[ ! $B2_ENDPOINT =~ ^https://s3\.[a-z]+-[a-z]+-[0-9]{3}\.backblazeb2\.com$ ]] || \
  [[ ! $B2_REGION =~ ^[a-z]+-[a-z]+-[0-9]{3}$ ]]; then
  echo "Invalid Backblaze bucket, prefix, endpoint, or region configuration" >&2
  exit 2
fi

export AWS_ACCESS_KEY_ID=$B2_APPLICATION_KEY_ID
export AWS_SECRET_ACCESS_KEY=$B2_APPLICATION_KEY
export AWS_DEFAULT_REGION=$B2_REGION
export AWS_PAGER=
AWS=("$AWS_CLI" --endpoint-url "$B2_ENDPOINT" --no-cli-pager)
REMOTE="s3://$BACKUP_BUCKET/$BACKUP_PREFIX"

case ${1:-} in
  --list)
    [[ $# -eq 1 ]] || { echo "Usage: $0 --list" >&2; exit 2; }
    "${AWS[@]}" s3 ls "$REMOTE/"
    exit 0
    ;;
  --download)
    [[ $# -eq 2 ]] || { echo "Usage: $0 --download ai-trader-TIMESTAMP.sql.gz" >&2; exit 2; }
    filename=$2
    [[ $filename =~ ^ai-trader-[0-9]{8}T[0-9]{6}Z\.sql\.gz$ ]] || {
      echo "Invalid backup filename" >&2
      exit 2
    }
    install -d -m 0700 "$BACKUP_DIR"
    destination="$BACKUP_DIR/$filename"
    [[ ! -e $destination ]] || { echo "Local backup already exists: $destination" >&2; exit 2; }
    temporary="$BACKUP_DIR/.$filename.download.tmp"
    trap 'rm -f "$temporary"' EXIT
    "${AWS[@]}" s3 cp "$REMOTE/$filename" "$temporary" --only-show-errors
    gzip -t "$temporary"
    mv "$temporary" "$destination"
    printf 'Downloaded and verified %s\n' "$destination"
    exit 0
    ;;
  "")
    ;;
  *)
    echo "Usage: $0 [--list | --download ai-trader-TIMESTAMP.sql.gz]" >&2
    exit 2
    ;;
esac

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

"${AWS[@]}" s3 cp "$destination" "$REMOTE/$filename" --only-show-errors
# Fail the service if the uploaded object cannot be read back by this scoped key.
"${AWS[@]}" s3api head-object \
  --bucket "$BACKUP_BUCKET" \
  --key "$BACKUP_PREFIX/$filename" \
  --query 'ContentLength' \
  --output text > /dev/null

# Keep recent local recovery copies; the private B2 lifecycle hides/deletes older objects.
find "$BACKUP_DIR" -maxdepth 1 -type f -name 'ai-trader-*.sql.gz' -mtime +7 -delete
printf 'Uploaded and verified PostgreSQL backup %s in bucket %s\n' "$BACKUP_PREFIX/$filename" "$BACKUP_BUCKET"
