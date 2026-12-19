# DigitalOcean paper-trading deployment

This runbook deploys the existing Kimi/Callosum and Alpaca **paper** system to one DigitalOcean droplet. The worker runs continuously; the dashboard is reachable only from devices connected to your Tailscale tailnet. PostgreSQL backups are uploaded to a private Backblaze B2 bucket.

No command in this guide enables live trading. Deployment writes `TRADING_MODE=paper` and `ALPACA_PAPER=true`, and both the worker launcher and deployment smoke check refuse any other combination.

## Architecture and trust boundaries

```text
Your browser
  | Tailscale + tailnet ACL, HTTPS :443
  v
Tailscale Serve on the DigitalOcean droplet
  | 127.0.0.1:8000
  v
Web container                 Worker container (exactly one)
  |                              |
  +------ private Docker network +
             |             |
       PostgreSQL         Redis AOF
       named volume       named volume

GitHub Actions -- ephemeral tag:ci node + Tailscale SSH --> application deploy
Worker ----------- outbound HTTPS -------------------------> Alpaca paper/Callosum
Backup timer ----- outbound HTTPS + scoped B2 key ---------> private B2 bucket
```

- Terraform creates one Ubuntu 24.04 x64 droplet in `lon1`, defaulting to `s-1vcpu-2gb`: 1 vCPU, 2 GB RAM, and 50 GB SSD. Cloud-init adds 2 GB of emergency swap.
- A DigitalOcean cloud firewall has no public inbound dashboard, PostgreSQL, or Redis rule. Initial public SSH is limited to one administrator IPv4 `/32` and can be removed after Tailscale SSH is verified.
- Docker publishes only `127.0.0.1:8000`. PostgreSQL and Redis have no host ports. Tailscale Serve provides tailnet-only HTTPS; **Funnel is never enabled**.
- Named volumes persist PostgreSQL and Redis AOF data across container restarts. Daily PostgreSQL dumps go to a private, lifecycle-managed B2 bucket.
- A bucket- and `postgres/` prefix-restricted B2 application key is delivered through the approved GitHub environment to a root-only VM file. No Backblaze master key or DigitalOcean token is stored on the VM.
- Terraform manages the droplet, firewall, SSH public key, tags, and tailnet policy. GitHub Actions manages application revisions and backup credentials. Application and B2 secrets never enter Terraform, cloud-init, Git, or container images.

## 24/5 trading behavior and protection limits

The continuously running worker schedules shadow evaluation and existing-position protection from Alpaca's real calendar:

- Overnight runs from 20:00 to 04:00 ET before an Alpaca trade date, normally starting Sunday through Thursday. A full holiday suppresses the immediately preceding overnight session; trading can resume on the holiday evening for the next trading day.
- Pre-market starts at 04:00 ET. Regular and early-close times come from the calendar. Full-day after-hours trading ends at 20:00 ET; half-days have no after-hours session.
- Alpaca explicitly keeps the full overnight session after a half-day, including the Friday after US Thanksgiving. Ordinary Friday nights and other weekend periods stay closed. Overnight fills are logged with Alpaca's next trade date rather than assumed to belong to the evening's calendar date.
- A missing or out-of-range calendar fails closed. The cached real calendar is refreshed every six hours when available; there is no weekday-only holiday fallback.

Latest quotes and snapshots use `feed=overnight` overnight and `feed=iex` in other sessions. Extended-session scanning and monitoring require a valid bid/ask timestamp no more than 15 minutes old. The free overnight quote is indicative and its trade is delayed, so entries and exits use the bid/ask rather than the delayed last trade. Historical analysis bars continue to use IEX.

The reviewed deployment keeps `ORDER_SUBMISSION_ENABLED=false` and `EXTENDED_HOURS_ENTRIES_ENABLED=false`, so no new entries are submitted. If a separate paper-parity release enables regular entries, they use marketable limits with Alpaca-attached protective stops and the all-session slippage cap. Extended-hours entries additionally require their own reviewed protection release. Unfilled orders are polled and canceled so Alpaca cannot carry an unattended `day` order into a later session. Only terminal fills create trades, using actual filled quantity and average price. Ambiguous submissions/cancellations quarantine the affected symbol and block entries; owned cleanup requires exact client-order and fill evidence rather than whole-symbol liquidation.

Existing extended positions rely on the worker's software monitor and limit exits, not broker-attached stops. Monitoring can be delayed by its 60-second interval, halts, gaps, stale data, closed sessions, or unfilled limits. Wide, invalid, or stale quotes cannot trigger a software exit or cancel broker-native protection. Software protection is weaker than a broker-held stop and must be considered when reviewing overnight risk. Regular positions retain their broker stop.

## Cost and resource limits

At the time of this migration, DigitalOcean publishes the selected 2 GB plan at **$12/month**, billed hourly up to the monthly cap. Confirm the current size slug and price in the plan/output before applying. The droplet starts incurring charges when created. Taxes, transfer overage, and optional services are separate. Paid DigitalOcean whole-droplet backups are disabled; this runbook uses application-consistent B2 dumps instead.

Backblaze publishes the first **10 GB of B2 storage as free**. Storage above that allowance, excess API usage, and non-free egress can incur charges. Lifecycle expiry controls retention but is not a billing cap. Check both providers' current pricing and configure billing alerts.

Two GB is a small production allocation. Swap reduces out-of-memory failures during builds and spikes, but sustained swapping can interrupt monitoring. Check memory after deployment and deliberately upgrade to 4 GB if needed; do not treat swap as additional RAM.

**Callosum is separate from hosting and B2 charges.** `LLM_MONTHLY_CAP_USD=0` disables the application-side estimate cap; a positive value enables an optional internal cap. Neither setting is a Callosum billing limit or guarantee, and estimated usage accounting remains enabled. Configure provider billing alerts independently. Alpaca credentials must belong to a paper account.

## 1. Prerequisites

Install locally:

- Terraform 1.9.2 or newer.
- Tailscale on your administrator device, plus `rsync` if using manual deployment.
- An SSH key pair for initial recovery, for example `ssh-keygen -t ed25519 -f ~/.ssh/ai-trader-digitalocean`. Only its public key goes in `terraform.tfvars`.

Create or confirm:

1. A DigitalOcean account with billing verification and a token permitted to manage droplets, cloud firewalls, SSH keys, and tags. Keep the token in the administrator shell, not in Git.
2. A Backblaze account with B2 Cloud Storage enabled.
3. A Tailscale Personal tailnet. Join the browser/admin device to it.
4. An Alpaca paper key/secret pair and a Callosum tenant key with access to `kimi-k3.1:nvidia-b300`.
5. A GitHub `paper` environment with deployment restricted to `main` and a required reviewer. This is the explicit approval boundary before application deployment.

Do not paste any private key or application secret into a tracked file.

## 2. Prepare the tailnet safely

`tailscale_acl.this` owns the **entire tailnet policy file**, not just the rules shown in `infra/tailscale.tf`. Importing it does not preserve settings omitted from Terraform: the next apply replaces the file with the declared policy.

For an existing tailnet, first export/back up its policy from the Tailscale admin console. Merge all existing `acls`, groups, grants, SSH rules, tags, node attributes, and tests that must remain into `infra/tailscale.tf`. In particular, do not accidentally remove a pre-existing default `acls` rule when adding the supplied `grants`.

The checked-in policy preserves this personal tailnet's existing default allow-all grant and self-SSH rule. Consequently, the additional grants document the required application paths but do not provide deny-by-default network segmentation between tailnet devices. The SSH rules still restrict the tagged CI identity to `ubuntu` on `tag:ai-trader`, and the DigitalOcean firewall denies unsolicited public ingress. Use a dedicated tailnet or a separately reviewed policy migration if you need network segmentation inside the tailnet.

Before creating tagged OAuth clients, ensure the existing policy declares owners for `tag:ai-trader` and `tag:ci`; the supplied `tagOwners` block shows the intended definitions. Preserve the rest of the current policy while seeding those tags.

Create two OAuth clients in Tailscale **Settings → Trust credentials**:

1. **Terraform client**, used only from your administrator shell:
   - `policy_file` write
   - `devices:core:read` and `devices:posture_attributes` write, required by current policy-management APIs
   - `dns` write
   - `networking_settings` write for HTTPS certificates
   - `auth_keys` write scoped to `tag:ai-trader`
2. **GitHub CI client**:
   - only `auth_keys` write, scoped to `tag:ci`

Export the Terraform client and DigitalOcean token without writing them to tracked files or shell history:

```bash
export TAILSCALE_OAUTH_CLIENT_ID='your-terraform-client-id'
read -r -s -p 'Tailscale Terraform OAuth secret: ' TAILSCALE_OAUTH_CLIENT_SECRET
export TAILSCALE_OAUTH_CLIENT_SECRET
printf '\n'
read -r -s -p 'DigitalOcean API token: ' DIGITALOCEAN_TOKEN
export DIGITALOCEAN_TOKEN
printf '\n'
```

The CI client is stored only in GitHub environment secrets later. Revoke either OAuth client or the DigitalOcean token if exposed.

The Terraform HTTPS setting allows Serve to obtain a certificate. Certificate Transparency publishes the machine name and tailnet DNS name; use the nonsensitive default `ai-trader-paper` or choose another nonsensitive hostname. This disclosure does not make the service publicly reachable.

## 3. Create the private B2 backup destination

B2 is deliberately configured outside Terraform so its credentials never enter infrastructure state or cloud-init.

In **Backblaze B2 Cloud Storage → Buckets**, create a bucket with:

- a globally unique lowercase name, such as `ai-trader-paper-backups-YOUR-RANDOM-SUFFIX`;
- **Private** files, never public;
- default **SSE-B2/AES256** encryption;
- Object Lock disabled so lifecycle expiry can work.

Record the bucket's exact S3 endpoint, normally `https://s3.REGION.backblazeb2.com`.

Open the bucket's **Lifecycle Settings**, select custom lifecycle rules, and configure the `postgres/` path with:

- `daysFromUploadingToHiding = 30`;
- `daysFromHidingToDeleting = 1`;
- unfinished large-file/multipart expiry after 7 days if that setting is offered.

This hides daily objects after 30 days and permanently deletes their old versions approximately one day later; B2 processing is asynchronous. Manage lifecycle rules through one interface rather than mixing console/native and S3 lifecycle updates.

In **Application Keys**, create a key named `ai-trader-paper-postgres` with:

- access to **only the new backup bucket**;
- **Read and Write** access for upload, list, verification, and restore;
- file-name prefix **`postgres/`**;
- no account-wide bucket access. **Allow List All Bucket Names** is not required by this deployment's object-level commands.

Save the displayed `keyID` and `applicationKey` directly into the GitHub `paper` environment secrets in step 6. The application key is shown only once. Do not use the Backblaze master application key for VM backups.

## 4. Create DigitalOcean and Tailscale infrastructure

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars
```

Edit the ignored `terraform.tfvars`:

- Keep `region="lon1"` and `droplet_size="s-1vcpu-2gb"` unless you deliberately choose another supported region or the 4 GB size after checking availability/pricing.
- Set `ssh_admin_cidr` to your current public IPv4 with `/32`, not `0.0.0.0/0`.
- Set `ssh_public_key` to the contents of `~/.ssh/ai-trader-digitalocean.pub`.
- Keep `enable_public_ssh=true` for initial recovery.
- Leave `tailscale_acl_overwrite_existing=false` and import the existing singleton resources only after merging the current policy.

Then run:

```bash
terraform init
terraform import tailscale_acl.this acl
terraform import tailscale_dns_preferences.this dns_preferences
terraform import tailscale_tailnet_settings.this tailnet_settings
terraform fmt -check -recursive
terraform validate
terraform plan -out=paper.tfplan
```

Read the complete plan before applying. Confirm that it contains exactly one intended droplet, no inbound ports `80`, `443`, `8000`, `5432`, or `6379`, no unexpected droplet replacement, and no Tailscale policy deletion. A droplet replacement requires the explicit procedure in section 10, including replacement of the single-use Tailscale bootstrap key.

Only after that review:

```bash
terraform apply paper.tfplan
terraform output
```

The one-time Tailscale bootstrap key is sensitive while valid, single-use, and expires after one hour. It is deleted from the VM filesystem after enrollment, although expired user data can remain in DigitalOcean metadata. Like any Terraform state, local state can contain sensitive values and is Git-ignored; do not upload or commit it. The key can remain as expired metadata in state until the resource is replaced.

Cloud-init creates the unprivileged `ubuntu` administrator, installs Docker, Tailscale, the pinned AWS CLI, swap, firewall rules, unattended security updates, and the Serve unit. The Serve launcher retries for up to 120 seconds because `tailscaled.service` can report active while the node is still in `NoState`. Normal application deployments install the same checked-in launcher and unit, so an existing droplet receives boot-recovery fixes without cloud-init replacement. Cloud-init does not install application/B2 credentials or start a trading worker.

## 5. Verify private administration and remove public SSH

Use the restricted initial connection to wait for bootstrap:

```bash
PUBLIC_IP=$(terraform output -raw instance_public_ip)
ssh -i ~/.ssh/ai-trader-digitalocean "ubuntu@$PUBLIC_IP"
cloud-init status --wait
sudo tailscale status
sudo tailscale serve status
swapon --show
free -h
```

From a separate administrator terminal connected to Tailscale, verify the path that CI and future recovery will use:

```bash
tailscale ssh ubuntu@ai-trader-paper
whoami
sudo -n true
sudo tailscale serve status
```

The interactive administrator rule uses Tailscale SSH check mode. Complete browser reauthentication if prompted. Confirm that you can access the DigitalOcean console to stop/reboot the droplet and that the private B2 bucket exists before giving up the initial network recovery path.

Return to `infra/terraform.tfvars`, set `enable_public_ssh=false`, then run:

```bash
terraform plan -out=remove-public-ssh.tfplan
terraform apply remove-public-ssh.tfplan
```

This removes only the cloud firewall's public SSH ingress rule; it does not replace the droplet. The original restricted UFW rule can remain as redundant host-level configuration. Tailscale SSH continues to work because it uses the tailnet, not public port 22.

## 6. Configure and run application deployment

Add these GitHub **`paper` environment secrets**:

- `CALLOSUM_API_KEY`
- `ALPACA_API_KEY`
- `ALPACA_SECRET_KEY`
- `POSTGRES_PASSWORD`: an independently generated 32–128 character alphanumeric value
- `TS_OAUTH_CLIENT_ID` and `TS_OAUTH_SECRET`: the CI client, not the Terraform client
- `B2_APPLICATION_KEY_ID` and `B2_APPLICATION_KEY`: the bucket/prefix-scoped key from step 3

Add these **`paper` environment configuration variables**:

- `B2_BUCKET`: the exact private bucket name
- `B2_ENDPOINT`: the bucket's `https://s3.REGION.backblazeb2.com` endpoint

Add repository configuration variables, because the job-level deployment gate must be readable before environment approval:

- `DEPLOY_HOST=ai-trader-paper` (or the exact `tailscale_hostname` selected)
- `DEPLOY_ENABLED=false` until every infrastructure check above is complete
- Optional: `EXTENDED_MAX_ENTRY_SLIPPAGE_PCT=0.5`. This legacy ceiling applies only if a separate release enables extended-hours entries; the application accepts values greater than 0 and at most 2. If unset, deployment writes `0.5`. The all-session `MAX_ENTRY_SLIPPAGE_PCT=0.5` and `EXTENDED_HOURS_ENTRIES_ENABLED=false` safeguards are written explicitly.

The generated application environment explicitly sets `TRADING_MODE=paper`, `ALPACA_PAPER=true`, and `ORDER_SUBMISSION_ENABLED=false`. This shadow release persists execution intents without placing new entries. Recovery may resolve exactly owned stale entry orders, and monitoring may cancel related orders or submit risk-reducing paper exits for existing positions. Ambiguous ownership blocks affected entries and is never resolved by whole-symbol liquidation. Never enable submission by editing only the VM file: use a reviewed code/deployment change so the setting persists. Live trading remains prohibited.

Keep the database password stable across normal deploys. The PostgreSQL image uses `POSTGRES_PASSWORD` to initialize a new volume; changing only GitHub/.env later does not change an existing database role password.

After pushing the deployment files to `main`, set `DEPLOY_ENABLED=true`. Run **Verify and deploy paper trading → Run workflow**, supplying the full commit SHA. The workflow:

1. Runs the mocked test suite, compile/lint checks, Compose validation, image build, and Terraform validation.
2. Waits for GitHub `paper` environment approval before starting the deployment job.
3. Joins the tailnet as an ephemeral `tag:ci` node.
4. Copies the revision with rsync over Tailscale SSH and writes application/B2 secrets through standard input. The application file is VM-only; the B2 file is root-only.
5. Builds the image, verifies `/health` reports paper mode, and makes one minimal streaming Callosum completion per distinct configured model. Read-only Alpaca checks cover the active paper account, overnight account configuration, real calendar, eligible/unhalted assets, and both overnight latest-quote and snapshot access. Actual completion access is tested because a tenant's `/models` catalogue can omit enabled models. The small completions can incur provider usage charges; no order is placed or modified. A failed check prevents the new worker from starting, while the previous worker normally remains running.
6. Starts exactly one worker, enables restart/backup units, and tests a real PostgreSQL upload and remote object readback.

### Additive database upgrade

Take and verify a PostgreSQL backup before starting a revision containing this integrity release. Startup uses `create_all` for execution, reservation, recovery-incident, and daily-risk tables, then applies additive-only `ALTER TABLE ... ADD COLUMN` statements for new nullable reservation and trade lineage/accounting fields. It does not drop or rewrite existing trades. Existing open trades still require broker-fill reconciliation; nullable new fields are not backfilled with quotes, current timestamps, estimated quantities, or estimated PnL. Legacy duplicate reservations without an exact persisted quantity fail closed.

After startup, inspect the schema and logs before relying on shadow recovery and protection. Confirm the new tables and columns, exactly one worker, and no migration errors. Do not manually populate missing fill timestamps, prices, quantities, reservation sizes, or PnL to make old rows appear complete.

Subsequent pushes to `main` deploy only when `DEPLOY_ENABLED=true` and environment approval passes. Set it to `false` to freeze application deployments without stopping the existing worker.

For a manual deployment from an administrator Tailscale device, export the four application secrets, two B2 secrets, `B2_BUCKET`, and `B2_ENDPOINT` in the current shell, then run:

```bash
export DEPLOY_HOST=ai-trader-paper
export DEPLOY_REVISION="$(git rev-parse HEAD)"
./deploy/deploy.sh
```

Do not put secrets on the command line.

## 7. Validate operation, isolation, and memory

On the VM:

```bash
cd /opt/ai-trader/app/deploy
docker compose --env-file ../.env -f compose.yaml ps
test "$(docker compose --env-file ../.env -f compose.yaml ps --status running -q worker | wc -l)" -eq 1
docker compose --env-file ../.env -f compose.yaml exec -T worker \
  python -c 'from src.config import settings; assert settings.is_paper and settings.alpaca_paper and not settings.order_submission_enabled and not settings.extended_hours_entries_enabled; assert settings.flag_score_threshold == 55 and settings.top_setup_score_threshold == 65 and settings.llm_monthly_cap_usd == 0; print("paper shadow safeguards verified")'
sudo systemctl list-timers ai-trader-backup.timer
sudo systemctl status ai-trader-backup.service --no-pager
sudo -n ls -l /opt/ai-trader/backups
free -h
swapon --show
docker stats --no-stream
df -h /
```

Inspect the live calendar routing and overnight universe without submitting or modifying an order:

```bash
cd /opt/ai-trader/app/deploy
docker compose --env-file ../.env -f compose.yaml exec -T worker python - <<'PY'
import asyncio
from datetime import datetime, timezone

from src.config import settings
from src.markets.alpaca.adapter import AlpacaAdapter
from src.markets.alpaca.sessions import trade_date_at


async def main():
    adapter = AlpacaAdapter()
    try:
        session = await adapter.trading_session()
        eligible = await adapter._universe.get_symbols(overnight=True)
        trade_date = trade_date_at(datetime.now(timezone.utc), adapter._calendar_days)
        print({
            "paper": settings.is_paper and settings.alpaca_paper,
            "session": session.value,
            "feed": session.data_feed,
            "trade_date": trade_date.isoformat() if trade_date else None,
            "overnight_eligible_count": len(eligible),
            "extended_max_entry_slippage_pct": settings.extended_max_entry_slippage_pct,
        })
    finally:
        await adapter.close()


asyncio.run(main())
PY
```

`session=closed` is expected outside an active session and is not a provider failure. The deployment smoke check must nevertheless find overnight capability, at least one eligible asset, a usable calendar, and valid overnight quote/snapshot responses before it starts the new worker.

Get the exact HTTPS URL from `sudo tailscale serve status`. While your browser device is connected to Tailscale, open:

```text
https://ai-trader-paper.YOUR-TAILNET.ts.net/health
https://ai-trader-paper.YOUR-TAILNET.ts.net/dashboard
```

The health response must include `"mode":"paper"`, `"execution_mode":"shadow"`, and `"order_submission_enabled":false`. If broker PnL is unavailable, `/api/pnl` returns HTTP 503 and the dashboard displays **PnL unavailable**, not zeroes or a database estimate. Disconnect Tailscale on the browser device and confirm the dashboard becomes unreachable; reconnect and confirm it returns. Disconnecting the browser does not stop the droplet worker. From outside the tailnet, the public IPv4 must not respond on ports `443`, `8000`, `5432`, or `6379`.

Useful logs:

```bash
docker compose --env-file ../.env -f compose.yaml logs --tail=200 worker
docker compose --env-file ../.env -f compose.yaml logs --tail=100 web
sudo journalctl -u ai-trader-backup.service --since today --no-pager
sudo journalctl -u tailscale-serve.service --since today --no-pager
```

Watch for `entry_cancel_unconfirmed`, `alpaca_cancel_unconfirmed`, `execute_uncertain_entry_cleanup`, and `extended_close_not_filled`. If cancellation or cleanup fails, inspect the Alpaca paper account's open orders and positions before replaying any event or deploying again; an ambiguous order can fill after the last API response. Do not create a duplicate database trade to make the dashboard agree with the broker.

If memory remains under pressure or swap is continually active, take a verified backup and deliberately resize to `s-2vcpu-4gb` after reviewing the current price and plan. This shadow release places no new entries; existing-position protection and recovery remain active, and live trading is never enabled. Callosum failures still make committee decisions fail closed; learning remains evidence-only.

## 8. Restart recovery

Docker and systemd restart the stack after a droplet reboot. PostgreSQL and Redis use named volumes on the droplet disk; Redis uses AOF with `appendfsync everysec`. Swap and Serve are enabled as boot configuration/units. The Serve unit retries its tailnet-only proxy configuration until Tailscale leaves `NoState`; confirm both `systemctl is-active tailscale-serve.service` and `tailscale serve status` after every reboot.

Test during a paper-only maintenance window:

```bash
sudo reboot
```

After the droplet and Tailscale return, repeat the one-worker, paper-setting, health, session-routing, dashboard, and memory checks. Before consuming new events, the worker resolves recoverable execution intents through deterministic client order IDs and reconciles open trades from broker fills. It never blindly resubmits a stale signal. Daily-risk use is reloaded from persistent reservations rather than reset by restart. The worker then resumes its 30-second scan and 60-second recovery/monitor loops and reads persisted stream state before new stream entries. Compare execution intents and database open trades with Alpaca paper positions and open orders, especially after an unclean shutdown or an ambiguous submission/cancellation log.

For any separately enabled paper-submission release, regular-session broker stops remain at Alpaca during a worker outage, but extended-hours software protection does not run while the worker or market session is unavailable. After recovery, the monitor uses fresh session quotes and retries an exit when appropriate; it cannot recover a price that gapped during downtime. Confirm that no unfilled entry remains open without a corresponding monitored trade, and that no terminal fill is recorded without its actual price, quantity, and timezone-aware timestamp.

AOF is not an exactly-once guarantee or an off-VM backup. A crash can lose recent Redis operations, and in-flight work must not be assumed complete. PostgreSQL trade records and the Alpaca paper account are the recovery references; inspect both after an unclean shutdown. Never run `docker compose down -v`, which deletes the named data volumes.

Check `/var/run/reboot-required` after unattended security updates and schedule a reboot deliberately rather than allowing an unreviewed trading interruption.

## 9. Backup and restore

The backup timer runs daily at 03:17 UTC with up to 30 minutes randomized delay and catches up after downtime. Each dump is gzip-tested before upload, and the uploaded object is read back with `HeadObject`. Recent local copies remain on the droplet for approximately seven days. B2 lifecycle settings hide/delete older objects as configured in step 3. The bucket is private and new uploads use SSE-B2/AES256 by default.

List remote backups from the VM:

```bash
sudo -n /usr/local/sbin/ai-trader-backup --list
```

### Restore a selected backup

Use a planned paper maintenance window. A restore rolls back the database, not Alpaca's paper account. The restore command disables the boot unit, stops the worker, and restores in one PostgreSQL transaction. It restarts only the web service; the worker stays stopped even if the VM reboots.

Download an object if its local copy is gone:

```bash
BACKUP_FILE=ai-trader-YYYYMMDDTHHMMSSZ.sql.gz
sudo -n /usr/local/sbin/ai-trader-backup --download "$BACKUP_FILE"
```

The download helper accepts only the expected timestamped filename and gzip-tests it before moving it into the backup directory. Verify and restore:

```bash
sudo -n gzip -t "/opt/ai-trader/backups/$BACKUP_FILE"
sudo -n env RESTORE_CONFIRM=ai_trader \
  /usr/local/sbin/ai-trader-restore "/opt/ai-trader/backups/$BACKUP_FILE"
```

Before starting the worker, compare database open trades with actual Alpaca paper positions and orders:

```bash
cd /opt/ai-trader/app/deploy
docker compose --env-file ../.env -f compose.yaml exec -T postgres \
  psql -U ai_trader -d ai_trader -c "SELECT symbol, quantity, status FROM trades WHERE status = 'open';"
```

Resolve discrepancies deliberately in the paper account/database. Then start one worker and re-enable normal boot recovery:

```bash
docker compose --env-file ../.env -f compose.yaml up -d --no-build --scale worker=1 worker
sudo -n systemctl enable ai-trader.service
test "$(docker compose --env-file ../.env -f compose.yaml ps --status running -q worker | wc -l)" -eq 1
curl -fsS http://127.0.0.1:8000/health
```

Do not start the worker if restore failed or reconciliation is incomplete.

## 10. Roll back, resize, or rebuild

### Application rollback

Choose a previously verified full commit SHA and run the deployment workflow manually with that SHA. The same tests, read-only smoke checks, backup check, and approval gate apply. Code and image roll back; named volumes and `.env` are preserved. Database contents are not rolled back automatically. Alpaca positions and orders are not rolled back either: inspect them first, and do not assume an older worker can manage a newer extended-hours position or open order safely. Reconcile discrepancies before resuming normal operation.

If deployment fails before worker recreation, the previous worker normally continues running. Inspect workflow/container logs, then redeploy either a fixed revision or the last known-good SHA. Do not use `down -v` as rollback.

### Droplet resize

Take a fresh B2 backup first. Change `droplet_size` to `s-2vcpu-4gb`, review a full `terraform plan`, and schedule the resize during a paper maintenance window. `resize_disk=false` avoids silently making disk expansion permanent. Confirm exactly what the provider plans before applying, then repeat health, one-worker, backup, and memory checks.

### Droplet replacement

Replacing the droplet destroys its local Docker volumes; an off-VM PostgreSQL backup is required. Redis stream state is not restored.

1. Confirm and download a current PostgreSQL backup. Stop the worker.
2. Back up `terraform.tfvars` and Terraform state securely.
3. Remove the old non-ephemeral machine from the Tailscale machines page so the replacement can reuse its hostname.
4. Replace both the droplet and its expired/single-use bootstrap key:

   ```bash
   terraform plan -out=rebuild.tfplan \
     -replace=digitalocean_droplet.this \
     -replace=tailscale_tailnet_key.bootstrap
   terraform apply rebuild.tfplan
   ```

5. Verify cloud-init and Tailscale SSH. Deploy the application in maintenance mode so no worker starts:

   ```bash
   export DEPLOY_START_WORKER=false
   ./deploy/deploy.sh
   unset DEPLOY_START_WORKER
   ```

6. Restore the selected backup using section 9, reconcile the Alpaca paper account, then start one worker and re-enable `ai-trader.service`.

Changing the managed SSH key forces droplet replacement. Image and `user_data` changes are ignored after creation so image refreshes, cloud-init edits, and SSH firewall-variable changes cannot silently destroy the VM or its Docker volumes. Applying revised cloud-init therefore requires the explicit droplet and bootstrap-key replacement procedure above. If any plan shows droplet replacement, stop and use that complete procedure rather than applying an ordinary plan.

### Infrastructure rollback/teardown

Review infrastructure changes with `terraform plan` and apply the prior reviewed configuration rather than destroying the active droplet. Full teardown is a separate destructive operation: disable CI deployment, stop the worker, download needed backups, and deliberately handle the B2 bucket/objects and Terraform state. It is not automated by the application workflow. B2 is outside Terraform, so destroying the droplet does not delete off-VM backups.

## 11. Protect Terraform state

The default backend is local. `terraform.tfstate*` and plans are Git-ignored and can contain the expired bootstrap key and infrastructure details. Restrict local file permissions, keep an encrypted off-device state backup, and do not run concurrent local applies. Never commit state or place it in the B2 backup bucket with application dumps.

If remote state is introduced later, use a backend with verified versioning and atomic locking. Do not assume every S3-compatible service supports the conditional writes required by Terraform's S3 `use_lockfile`; test that behavior before relying on it. Keep backend credentials separate from the VM's backup-scoped key.
