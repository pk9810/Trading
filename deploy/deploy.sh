#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEPLOY_USER=${DEPLOY_USER:-ubuntu}
DEPLOY_START_WORKER=${DEPLOY_START_WORKER:-true}
: "${DEPLOY_HOST:?Set DEPLOY_HOST to the VM Tailscale MagicDNS hostname}"

if [[ $DEPLOY_START_WORKER != true && $DEPLOY_START_WORKER != false ]]; then
  echo "DEPLOY_START_WORKER must be true or false" >&2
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
)
for name in "${required[@]}"; do
  value=${!name:-}
  if [[ -z $value ]]; then
    echo "Missing required secret: $name" >&2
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
  -e 'tailscale ssh' \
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
LLM_MONTHLY_CAP_USD=5.0
ALPACA_API_KEY=$ALPACA_API_KEY
ALPACA_SECRET_KEY=$ALPACA_SECRET_KEY
ALPACA_PAPER=true
TRADING_MODE=paper
POSTGRES_PASSWORD=$POSTGRES_PASSWORD
EOF

"${SSH[@]}" '
  set -e &&
  sudo -n install -m 0644 /opt/ai-trader/app/deploy/ai-trader.service /etc/systemd/system/ai-trader.service &&
  sudo -n install -m 0644 /opt/ai-trader/app/deploy/ai-trader-backup.service /etc/systemd/system/ai-trader-backup.service &&
  sudo -n install -m 0644 /opt/ai-trader/app/deploy/ai-trader-backup.timer /etc/systemd/system/ai-trader-backup.timer &&
  sudo -n install -m 0755 /opt/ai-trader/app/deploy/backup-postgres.sh /usr/local/sbin/ai-trader-backup &&
  sudo -n install -m 0755 /opt/ai-trader/app/deploy/restore-postgres.sh /usr/local/sbin/ai-trader-restore &&
  sudo -n systemctl daemon-reload
'
"${SSH[@]}" "AI_TRADER_START_WORKER=$DEPLOY_START_WORKER bash /opt/ai-trader/app/deploy/remote-start.sh"

printf 'Deployed revision %s to %s\n' "${DEPLOY_REVISION:-unknown}" "$DEPLOY_HOST"
