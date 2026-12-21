#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEPLOY_USER=${DEPLOY_USER:-ubuntu}
DEPLOY_START_WORKER=${DEPLOY_START_WORKER:-true}
extended_max_entry_slippage_pct=${EXTENDED_MAX_ENTRY_SLIPPAGE_PCT:-0.5}
: "${DEPLOY_HOST:?Set DEPLOY_HOST to the VM Tailscale MagicDNS hostname}"

if [[ $DEPLOY_START_WORKER != true && $DEPLOY_START_WORKER != false ]]; then
  echo "DEPLOY_START_WORKER must be true or false" >&2
  exit 2
fi
if [[ ! $extended_max_entry_slippage_pct =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "EXTENDED_MAX_ENTRY_SLIPPAGE_PCT must be a decimal; the application allows >0 and <=2" >&2
  exit 2
fi
if [[ ! $DEPLOY_HOST =~ ^[A-Za-z0-9.-]+$ ]] || [[ ! $DEPLOY_USER =~ ^[a-z_][a-z0-9_-]*$ ]]; then
  echo "Invalid DEPLOY_HOST or DEPLOY_USER" >&2
  exit 2
fi
for command_name in tailscale rsync; do
  command -v "$command_name" > /dev/null || {
    echo "Required command not found: $command_name" >&2
    exit 2
  }
done

required=(
  CALLOSUM_API_KEY
  ALPACA_API_KEY
  ALPACA_SECRET_KEY
  POSTGRES_PASSWORD
  B2_APPLICATION_KEY_ID
  B2_APPLICATION_KEY
  B2_BUCKET
  B2_ENDPOINT
)
for name in "${required[@]}"; do
  value=${!name:-}
  if [[ -z $value ]]; then
    echo "Missing required deployment value: $name" >&2
    exit 2
  fi
  if [[ $value == *$'\n'* || $value == *$'\r'* ]]; then
    echo "$name must be a single-line value" >&2
    exit 2
  fi
done
if [[ ! $POSTGRES_PASSWORD =~ ^[A-Za-z0-9]{32,128}$ ]]; then
  echo "POSTGRES_PASSWORD must be 32-128 alphanumeric characters for safe URL interpolation" >&2
  exit 2
fi
if [[ ! $B2_BUCKET =~ ^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$ ]]; then
  echo "B2_BUCKET must be a valid lowercase bucket name" >&2
  exit 2
fi
if [[ ! $B2_ENDPOINT =~ ^https://s3\.[a-z]+-[a-z]+-[0-9]{3}\.backblazeb2\.com$ ]]; then
  echo "B2_ENDPOINT must be the bucket's https://s3.REGION.backblazeb2.com endpoint" >&2
  exit 2
fi
if [[ ! $B2_APPLICATION_KEY_ID =~ ^[A-Za-z0-9_-]{10,128}$ ]] || \
  [[ ! $B2_APPLICATION_KEY =~ ^[A-Za-z0-9_+/=-]{10,128}$ ]]; then
  echo "Backblaze credentials contain unsupported characters" >&2
  exit 2
fi
b2_region=${B2_ENDPOINT#https://s3.}
b2_region=${b2_region%.backblazeb2.com}

# Tailscale SSH authenticates this administrator or tag:ci runner through the
# tailnet policy. No long-lived deployment SSH private key is needed.
SSH=(tailscale ssh "$DEPLOY_USER@$DEPLOY_HOST")
"${SSH[@]}" 'install -d -m 0755 /opt/ai-trader/app'
rsync -az --delete \
  --exclude='/.git/' \
  --exclude='/.env' \
  --exclude='/.env.*' \
  --exclude='/.venv*/' \
  --exclude='/venv/' \
  --exclude='/.local/' \
  --exclude='/.idea/' \
  --exclude='/.vscode/' \
  --exclude='/work/' \
  --exclude='/models/' \
  --exclude='/.terraform/' \
  --exclude='/infra/.terraform/' \
  --exclude='*.tfstate*' \
  --exclude='*.tfplan' \
  --exclude='*.tfvars' \
  --exclude='backend.hcl' \
  --exclude='crash.log' \
  --exclude='*.db' \
  --exclude='*.rdb' \
  --exclude='*.sqlite*' \
  --exclude='*.sql.gz' \
  --exclude='*.pyc' \
  --exclude='__pycache__/' \
  --exclude='/.pytest_cache/' \
  --exclude='/.ruff_cache/' \
  --exclude='/.mypy_cache/' \
  --exclude='.DS_Store' \
  -e "$ROOT/deploy/tailscale-rsync-ssh.sh" \
  "$ROOT/" "$DEPLOY_USER@$DEPLOY_HOST:/opt/ai-trader/app/"

# Secrets cross stdin, never command-line arguments. The file is outside the
# Docker build context through .dockerignore and is preserved by rsync excludes.
"${SSH[@]}" 'umask 077; cat > /opt/ai-trader/app/.env.tmp && mv /opt/ai-trader/app/.env.tmp /opt/ai-trader/app/.env' <<EOF
CALLOSUM_API_KEY=$CALLOSUM_API_KEY
CALLOSUM_BASE_URL=https://api.callosum.ai/v1
KIMI_TIMEOUT_SECONDS=75
LLM_ANALYST_MODEL=kimi-k3.1:nvidia-b300
LLM_COMMITTEE_MODEL=kimi-k3.1:nvidia-b300
LLM_LEARN_MODEL=kimi-k3.1:nvidia-b300
LLM_MONTHLY_CAP_USD=0
ALPACA_API_KEY=$ALPACA_API_KEY
ALPACA_SECRET_KEY=$ALPACA_SECRET_KEY
ALPACA_PAPER=true
TRADING_MODE=paper
# Reviewed paper-only submission: autonomous entries/exits use Alpaca paper.
# Live trading remains prohibited by the hard-coded paper settings above.
ORDER_SUBMISSION_ENABLED=true
STRATEGY_VERSION=score-55-65-paper-v1
# Approved paper-only risk limits; existing positions are never resized retroactively.
RISK_PER_TRADE=0.0125
DAILY_RISK_LIMIT=0.03
DAILY_REALIZED_LOSS_LIMIT=0.03
DAILY_EQUITY_DRAWDOWN_LIMIT=0.03
MAX_EXPOSURE=0.075
MAX_POSITION_EXPOSURE=0.03
FLAG_SCORE_THRESHOLD=55
TOP_SETUP_SCORE_THRESHOLD=65
QUOTE_MAX_AGE_SECONDS=900
MONITOR_MAX_SPREAD_PCT=1.0
# Normal close: block entries at 15:00 ET and begin liquidation at 15:30 ET.
# Early-close days use the same 60/30-minute buffers before Alpaca's actual close.
INTRADAY_ENTRY_CUTOFF_BEFORE_CLOSE_MINUTES=60
INTRADAY_LIQUIDATION_BEFORE_CLOSE_MINUTES=30
SCAN_INTERVAL=30
SCAN_MAX_FLAGGED=200
MAX_ENTRY_SLIPPAGE_PCT=0.5
EXTENDED_HOURS_ENTRIES_ENABLED=false
EXTENDED_MAX_ENTRY_SLIPPAGE_PCT=$extended_max_entry_slippage_pct
RECOVERY_GRACE_SECONDS=120
PROTECTION_INCIDENT_GRACE_SECONDS=300
POSTGRES_PASSWORD=$POSTGRES_PASSWORD
EOF

# Backblaze credentials cross stdin as well. The root-only file is readable by
# the backup unit, not by application containers or the unprivileged deploy user.
"${SSH[@]}" "sudo -n bash -c 'umask 077; install -d -m 0755 /etc/ai-trader; cat > /etc/ai-trader/backup.env.tmp; mv /etc/ai-trader/backup.env.tmp /etc/ai-trader/backup.env'" <<EOF
BACKUP_BUCKET=$B2_BUCKET
BACKUP_PREFIX=postgres
B2_APPLICATION_KEY_ID=$B2_APPLICATION_KEY_ID
B2_APPLICATION_KEY=$B2_APPLICATION_KEY
B2_ENDPOINT=$B2_ENDPOINT
B2_REGION=$b2_region
AWS_CLI=/opt/ai-trader/aws-cli-venv/bin/aws
EOF

"${SSH[@]}" '
  set -e &&
  sudo -n install -m 0644 /opt/ai-trader/app/deploy/ai-trader.service /etc/systemd/system/ai-trader.service &&
  sudo -n install -m 0644 /opt/ai-trader/app/deploy/ai-trader-backup.service /etc/systemd/system/ai-trader-backup.service &&
  sudo -n install -m 0644 /opt/ai-trader/app/deploy/ai-trader-backup.timer /etc/systemd/system/ai-trader-backup.timer &&
  sudo -n install -m 0644 /opt/ai-trader/app/deploy/tailscale-serve.service /etc/systemd/system/tailscale-serve.service &&
  sudo -n install -m 0755 /opt/ai-trader/app/deploy/backup-postgres.sh /usr/local/sbin/ai-trader-backup &&
  sudo -n install -m 0755 /opt/ai-trader/app/deploy/restore-postgres.sh /usr/local/sbin/ai-trader-restore &&
  sudo -n install -m 0755 /opt/ai-trader/app/deploy/tailscale-serve.sh /usr/local/sbin/ai-trader-tailscale-serve &&
  sudo -n systemctl daemon-reload &&
  sudo -n systemctl enable tailscale-serve.service &&
  sudo -n systemctl restart tailscale-serve.service
'
"${SSH[@]}" "AI_TRADER_START_WORKER=$DEPLOY_START_WORKER bash /opt/ai-trader/app/deploy/remote-start.sh"

printf 'Deployed revision %s to %s\n' "${DEPLOY_REVISION:-unknown}" "$DEPLOY_HOST"
