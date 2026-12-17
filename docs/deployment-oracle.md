# Oracle Always Free paper-trading deployment

This runbook deploys the existing Kimi/Callosum and Alpaca **paper** system to one Oracle Cloud Infrastructure (OCI) VM. The worker runs continuously; the dashboard is reachable only from devices connected to your Tailscale tailnet.

No command in this guide enables live trading. The production environment is written with `TRADING_MODE=paper` and `ALPACA_PAPER=true`, and both the worker launcher and deployment smoke check refuse any other combination.

## Architecture and trust boundaries

```text
Your browser
  | Tailscale + tailnet ACL, HTTPS :443
  v
Tailscale Serve on the OCI VM
  | 127.0.0.1:8000
  v
Web container                 Worker container (exactly one)
  |                              |
  +------ private Docker network +
             |             |
       PostgreSQL         Redis AOF
       named volume       named volume

GitHub Actions -- ephemeral tag:ci node + Tailscale SSH --> application deploy
Worker/backup timer -- outbound HTTPS --------------------> Alpaca paper/Callosum/OCI Object Storage
```

- OCI creates one Ubuntu 24.04 ARM64 `VM.Standard.A1.Flex`, by default with 2 OCPUs, 6 GB RAM, and a 50 GB boot volume.
- The subnet security list is empty. Its NSG has no public inbound dashboard, PostgreSQL, or Redis rule. Initial public SSH is limited to one administrator IPv4 `/32` and can be removed after Tailscale SSH is verified.
- Docker publishes only `127.0.0.1:8000`. PostgreSQL and Redis have no host ports. Tailscale Serve provides tailnet-only HTTPS; **Funnel is never enabled**.
- Named volumes persist PostgreSQL and Redis AOF data across container restarts. Daily PostgreSQL dumps go to a private, lifecycle-managed OCI Object Storage bucket.
- The VM receives instance-principal access to that backup bucket only. No OCI API private key is stored on the VM.
- Terraform manages infrastructure and the tailnet policy. GitHub Actions manages application revisions. Application credentials never enter Terraform, cloud-init, Git, or container images.

## Cost and availability limits

The selected compute and storage sizes fit OCI's current Always Free allowances in the home region: 1,500 A1 OCPU-hours and 9,000 GB-hours per month (equivalent to 2 OCPUs and 12 GB RAM), plus the account's block-storage and Object Storage allowances. Allowances are account-wide: existing A1 instances, boot volumes, and stored objects count against them. Confirm the current OCI Always Free terms before applying.

OCI does not guarantee A1 capacity. `Out of host capacity` can require another availability domain or a later retry. Idle Always Free instances can also be reclaimed under OCI's current policy. This design does not upgrade to a paid shape automatically.

**Callosum is not included in free hosting.** `LLM_MONTHLY_CAP_USD=5.0` is an internal accounting estimate enforced by the application; it is not a Callosum billing limit or guarantee. Set a provider-side budget/alert as well. Alpaca credentials must belong to a paper account.

## 1. Prerequisites

Install locally:

- Terraform 1.9.2 or newer. Terraform 1.12+ is required only for the optional native OCI remote-state migration.
- An OCI CLI/API configuration in `~/.oci/config`, using an OCI user permitted to create compute, networking, Object Storage, dynamic groups, and tenancy policies. Keep its private key outside the repository with mode `0600`.
- Tailscale on your administrator device, plus `rsync` if using the manual deployment alternative.
- An SSH key pair for initial OCI recovery access, for example `ssh-keygen -t ed25519 -f ~/.ssh/ai-trader-oci`. Only its public key goes in `terraform.tfvars`.

Create or confirm:

1. An OCI Always Free tenancy and its **home region**. The A1 instance must be created in that region.
2. A Tailscale Personal tailnet. Join the browser/admin device to it.
3. An Alpaca paper key/secret pair and a rotated Callosum tenant key with access to `kimi-k3.1:nvidia-b300`.
4. A GitHub `paper` environment with deployment restricted to `main` and a required reviewer. This provides an explicit approval boundary before application deployment.

Do not paste any private key or application secret into a tracked file.

## 2. Prepare the Tailnet safely

`tailscale_acl.this` owns the **entire tailnet policy file**, not just the rules shown in `infra/tailscale.tf`. Importing it does not preserve settings omitted from Terraform: the next apply replaces the file with the declared policy.

For an existing tailnet, first export/back up its policy. Merge all existing users, groups, grants/ACLs, SSH rules, tags, node attributes, and tests that must remain into `infra/tailscale.tf`. A dedicated tailnet can use the supplied minimal policy as-is.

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

Export the Terraform client credentials without writing them to disk or shell history:

```bash
export TAILSCALE_OAUTH_CLIENT_ID='your-terraform-client-id'
read -r -s -p 'Tailscale Terraform OAuth secret: ' TAILSCALE_OAUTH_CLIENT_SECRET
export TAILSCALE_OAUTH_CLIENT_SECRET
printf '\n'
```

The CI client is stored only in GitHub environment secrets later. Revoke either client if its secret is exposed.

The Terraform HTTPS setting allows Serve to obtain a certificate. Certificate Transparency publishes the machine name and tailnet DNS name; use the nonsensitive default `ai-trader-paper` or choose another nonsensitive hostname. This disclosure does not make the service publicly reachable.

## 3. Create OCI and Tailscale infrastructure

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars
```

Edit the ignored `terraform.tfvars`:

- Set `tenancy_ocid`, `compartment_ocid`, and the OCI home `region`.
- Set `ssh_admin_cidr` to your current public IPv4 with `/32`, not `0.0.0.0/0`.
- Set `ssh_public_key` to the contents of `~/.ssh/ai-trader-oci.pub`.
- Keep `enable_public_ssh=true` for initial recovery.
- Choose unique Object Storage bucket names. Buckets are private; the state bucket is versioned.
- Leave `tailscale_acl_overwrite_existing=false` and import the existing singleton resources instead.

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

Read the complete plan before applying. Confirm that it contains one A1 instance, no inbound ports `80`, `443`, `8000`, `5432`, or `6379`, and no unexpected Tailscale policy deletion. If A1 capacity fails in the selected availability domain, set another exact OCI availability-domain name in `terraform.tfvars` and plan again.

Only after that review:

```bash
terraform apply paper.tfplan
terraform output
```

The one-time Tailscale bootstrap key is sensitive while valid, single-use, and expires after one hour. It is deleted from the VM after enrollment. Like any Terraform state, local state can contain sensitive values and is Git-ignored; do not upload or commit it. The bootstrap key can remain as expired metadata in state until the resource is replaced.

Cloud-init installs Docker, Tailscale, the OCI CLI, firewall rules, unattended security updates, and the Serve unit. It does not install application credentials or start a trading worker.

## 4. Verify private administration and remove public SSH

Use the restricted initial connection to wait for bootstrap:

```bash
PUBLIC_IP=$(terraform output -raw instance_public_ip)
ssh -i ~/.ssh/ai-trader-oci "ubuntu@$PUBLIC_IP"
cloud-init status --wait
sudo tailscale status
sudo tailscale serve status
```

From a separate administrator terminal connected to Tailscale, verify the path that CI and future recovery will use:

```bash
tailscale ssh ubuntu@ai-trader-paper
whoami
sudo -n true
sudo tailscale serve status
```

The interactive administrator rule uses Tailscale SSH check mode. Complete the browser reauthentication if prompted. Confirm that you can also access the OCI console to stop/reboot the instance and that the backup bucket exists before giving up the initial network recovery path.

Return to `infra/terraform.tfvars`, set `enable_public_ssh=false`, then run:

```bash
terraform plan -out=remove-public-ssh.tfplan
terraform apply remove-public-ssh.tfplan
```

This removes only the NSG's public SSH ingress rule; it does not replace the VM. Optionally remove the now-redundant administrator-CIDR UFW rule after confirming `sudo ufw status`. Tailscale SSH continues to work because it uses the tailnet, not public port 22.

## 5. Configure and run application deployment

Add these GitHub **`paper` environment secrets**:

- `CALLOSUM_API_KEY`
- `ALPACA_API_KEY`
- `ALPACA_SECRET_KEY`
- `POSTGRES_PASSWORD`: an independently generated 32–128 character alphanumeric value
- `TS_OAUTH_CLIENT_ID` and `TS_OAUTH_SECRET`: the CI client, not the Terraform client

Add repository configuration variables (so the job-level deployment gate can always read them):

- `DEPLOY_HOST=ai-trader-paper` (or the exact `tailscale_hostname` you selected)
- `DEPLOY_ENABLED=false` until the infrastructure checks above are complete

Keep the database password stable across normal deploys. The PostgreSQL image uses `POSTGRES_PASSWORD` to initialize a new volume; changing only GitHub/.env later does not change an existing database role password.

After pushing the deployment files to `main`, set `DEPLOY_ENABLED=true`. Run **Verify and deploy paper trading → Run workflow**, supplying the full commit SHA. The workflow:

1. Runs the mocked test suite, compile/lint checks, Compose validation, image build, and Terraform validation.
2. Waits for the GitHub `paper` environment approval before starting the deployment job.
3. Joins the tailnet as an ephemeral `tag:ci` node.
4. Copies the revision with rsync over Tailscale SSH and writes secrets to VM-only `.env` through standard input.
5. Builds the image, verifies `/health` reports paper mode, and performs read-only `GET /models` and Alpaca paper `GET /v2/account` smoke checks. It does not request a model completion or place an order.
6. Starts exactly one worker, enables restart/backup units, and tests a real PostgreSQL backup upload.

Subsequent pushes to `main` deploy only when `DEPLOY_ENABLED=true` and the environment approval rules pass. Set it to `false` to freeze application deployments without stopping the existing worker.

For a manual deployment from an administrator Tailscale device, export the four application secrets in the current shell, then run:

```bash
export DEPLOY_HOST=ai-trader-paper
export DEPLOY_REVISION="$(git rev-parse HEAD)"
./deploy/deploy.sh
```

Do not put secrets on the command line.

## 6. Validate operation and isolation

On the VM:

```bash
cd /opt/ai-trader/app/deploy
docker compose --env-file ../.env -f compose.yaml ps
test "$(docker compose --env-file ../.env -f compose.yaml ps --status running -q worker | wc -l)" -eq 1
docker compose --env-file ../.env -f compose.yaml exec -T worker \
  python -c 'from src.config import settings; assert settings.is_paper and settings.alpaca_paper; print("paper safeguards verified")'
sudo systemctl list-timers ai-trader-backup.timer
sudo systemctl status ai-trader-backup.service --no-pager
sudo -n ls -l /opt/ai-trader/backups
```

Get the exact HTTPS URL from `sudo tailscale serve status`. While your browser device is connected to Tailscale, open:

```text
https://ai-trader-paper.YOUR-TAILNET.ts.net/health
https://ai-trader-paper.YOUR-TAILNET.ts.net/dashboard
```

The health response must include `"mode":"paper"`. Disconnect Tailscale on the browser device and confirm the dashboard becomes unreachable; reconnect and confirm it returns. Disconnecting the browser does not stop the VM worker. From outside the tailnet, the OCI public IP must not respond on ports `443`, `8000`, `5432`, or `6379`.

Useful logs:

```bash
docker compose --env-file ../.env -f compose.yaml logs --tail=200 worker
docker compose --env-file ../.env -f compose.yaml logs --tail=100 web
sudo journalctl -u ai-trader-backup.service --since today --no-pager
sudo journalctl -u tailscale-serve.service --since today --no-pager
```

The worker may now place **paper** orders automatically under the unchanged deterministic risk and execution rules. Callosum failures still make committee decisions fail closed; learning remains evidence-only.

## 7. Restart recovery

Docker and systemd restart the stack after a VM reboot. PostgreSQL and Redis use named volumes on the boot disk; Redis uses AOF with `appendfsync everysec`. Serve is enabled as a separate boot unit.

Test during a paper-only maintenance window:

```bash
sudo reboot
```

After the VM and Tailscale return, repeat the one-worker, paper-setting, health, and dashboard checks. The worker resumes its 60-second scan/monitor loops and reads persisted stream state before new stream entries.

AOF is not an exactly-once guarantee or an off-VM backup. A crash can lose recent Redis operations, and in-flight work must not be assumed complete. PostgreSQL trade records and the Alpaca paper account are the recovery references; inspect both after an unclean shutdown. Never run `docker compose down -v`, which deletes the named data volumes.

Check `/var/run/reboot-required` after unattended security updates and schedule a reboot deliberately rather than allowing an unreviewed trading interruption.

## 8. Backup and restore

The backup timer runs daily at 03:17 UTC with up to 30 minutes randomized delay and catches up after downtime. Each dump is gzip-tested before upload. Recent local copies remain on the VM for approximately seven days; objects under `postgres/` expire after `backup_retention_days` (30 by default). Object Storage is private and encrypted by OCI at rest.

List remote backups from the VM:

```bash
source /etc/ai-trader/backup.env
NAMESPACE=$("$OCI_CLI" --auth instance_principal os ns get --query 'data' --raw-output)
"$OCI_CLI" --auth instance_principal os object list \
  --namespace "$NAMESPACE" --bucket-name "$BACKUP_BUCKET" \
  --prefix postgres/ --query 'data[].name' --raw-output
```

### Restore a selected backup

Use a planned paper maintenance window. A restore rolls back the database, not Alpaca's paper account. The restore command disables the boot unit, stops the worker, and restores in one PostgreSQL transaction. It restarts only the web service; the worker stays stopped even if the VM reboots.

Download an object if its local copy is gone:

```bash
source /etc/ai-trader/backup.env
NAMESPACE=$("$OCI_CLI" --auth instance_principal os ns get --query 'data' --raw-output)
BACKUP_FILE=ai-trader-YYYYMMDDTHHMMSSZ.sql.gz
sudo -n "$OCI_CLI" --auth instance_principal os object get \
  --namespace "$NAMESPACE" --bucket-name "$BACKUP_BUCKET" \
  --name "postgres/$BACKUP_FILE" \
  --file "/opt/ai-trader/backups/$BACKUP_FILE"
```

Verify and restore it:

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

Do not start the worker if the restore failed or reconciliation is incomplete.

## 9. Roll back or rebuild

### Application rollback

Choose a previously verified full commit SHA and run the deployment workflow manually with that SHA. The same tests, read-only smoke checks, backup check, and approval gate apply. Code and the image roll back; named volumes and `.env` are preserved. Database contents are not rolled back automatically.

If deployment fails before worker recreation, the previous worker normally continues running. Inspect the workflow and container logs, then redeploy either a fixed revision or the last known-good SHA. Do not use `down -v` as a rollback.

### VM replacement

Replacing the VM destroys its boot-volume Docker volumes; an off-VM PostgreSQL backup is required. Redis stream state is not restored.

1. Confirm and download a current PostgreSQL backup. Stop the worker.
2. Back up `terraform.tfvars` securely and ensure remote Terraform state is available.
3. Remove the old non-ephemeral machine from the Tailscale machines page so the replacement can reuse its hostname.
4. Replace both the instance and its expired/single-use bootstrap key:

   ```bash
   terraform plan -out=rebuild.tfplan \
     -replace=oci_core_instance.this \
     -replace=tailscale_tailnet_key.bootstrap
   terraform apply rebuild.tfplan
   ```

5. Verify cloud-init and Tailscale SSH. Deploy the application in maintenance mode so no worker starts:

   ```bash
   export DEPLOY_START_WORKER=false
   ./deploy/deploy.sh
   unset DEPLOY_START_WORKER
   ```

6. Restore the selected backup using the procedure above, reconcile the Alpaca paper account, then start one worker and re-enable `ai-trader.service`.

A normal image refresh does not implicitly replace the VM: Terraform ignores changes to the selected Ubuntu image ID. Use this explicit replacement procedure when a rebuild is intended.

### Infrastructure rollback/teardown

Review infrastructure changes with `terraform plan` and apply the prior reviewed configuration rather than destroying the active VM. State and backup buckets have `prevent_destroy` protection. Full teardown is a separate destructive operation: disable CI deployment, stop the worker, download needed backups, and deliberately handle protected/versioned buckets and their objects. It is not automated by the application workflow.

## 10. Optional remote Terraform state

The initial apply is local so Terraform can create its own state bucket. Migrate afterward to the native OCI backend for locking and versioned remote state:

1. Upgrade to Terraform 1.12 or newer.
2. Copy `infra/backend-oci.tf.example` to `infra/backend.tf` and `infra/backend.hcl.example` to `infra/backend.hcl`.
3. Fill `backend.hcl` using `terraform output state_backend`. Keep credentials only in `~/.oci/config`; `backend.hcl` is Git-ignored.
4. Run:

   ```bash
   terraform init -migrate-state
   terraform plan
   ```

5. Confirm the plan reports no unintended changes and that the OCI object `paper/terraform.tfstate` exists. Securely remove leftover local `terraform.tfstate*` copies according to your operating system's sensitive-file deletion procedure.

Do not run concurrent local applies. The OCI native backend uses lock objects; never delete an active lock to bypass another operator's apply.
