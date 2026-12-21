import json
import os
import subprocess
from pathlib import Path


def test_deployer_explicitly_enables_paper_submission_without_live_trading():
    root = Path(__file__).resolve().parents[1]
    script = (root / "deploy" / "deploy.sh").read_text()
    paper_env = (root / "deploy" / "paper.env.example").read_text()

    for content in (script, paper_env):
        assert "TRADING_MODE=paper" in content
        assert "ALPACA_PAPER=true" in content
        assert "ORDER_SUBMISSION_ENABLED=true" in content
        assert "ORDER_SUBMISSION_ENABLED=false" not in content
        assert "EXTENDED_HOURS_ENTRIES_ENABLED=false" in content
        assert "TRADING_MODE=live" not in content
        assert "ALPACA_PAPER=false" not in content

    launcher = (root / "deploy" / "remote-start.sh").read_text()
    assert 'data.get("execution_mode") == "paper"' in launcher
    assert 'data.get("order_submission_enabled") is True' in launcher


def test_deployer_sets_thirty_second_full_market_scans():
    root = Path(__file__).resolve().parents[1]
    script = (root / "deploy" / "deploy.sh").read_text()
    paper_env = (root / "deploy" / "paper.env.example").read_text()

    assert "SCAN_INTERVAL=30" in script
    assert "SCAN_INTERVAL=60" not in script
    assert "SCAN_INTERVAL=30" in paper_env
    assert "SCAN_MAX_FLAGGED=200" in script
    assert "SCAN_MAX_FLAGGED=200" in paper_env
    assert "FLAG_SCORE_THRESHOLD=55" in script
    assert "FLAG_SCORE_THRESHOLD=55" in paper_env
    assert "TOP_SETUP_SCORE_THRESHOLD=65" in script
    assert "TOP_SETUP_SCORE_THRESHOLD=65" in paper_env
    assert "STRATEGY_VERSION=score-55-65-paper-v1" in script
    assert "STRATEGY_VERSION=score-55-65-paper-v1" in paper_env
    assert "LLM_MONTHLY_CAP_USD=0" in script
    assert "LLM_MONTHLY_CAP_USD=0" in paper_env
    assert "LLM_MONTHLY_CAP_USD=5.0" not in script
    assert "LLM_MONTHLY_CAP_USD=5.0" not in paper_env


def test_deployer_pins_intraday_entry_and_liquidation_schedule():
    root = Path(__file__).resolve().parents[1]
    script = (root / "deploy" / "deploy.sh").read_text()
    paper_env = (root / "deploy" / "paper.env.example").read_text()

    for setting in (
        "INTRADAY_ENTRY_CUTOFF_BEFORE_CLOSE_MINUTES=60",
        "INTRADAY_LIQUIDATION_BEFORE_CLOSE_MINUTES=30",
    ):
        assert setting in script
        assert setting in paper_env


def test_deployer_pins_approved_paper_risk_limits():
    root = Path(__file__).resolve().parents[1]
    script = (root / "deploy" / "deploy.sh").read_text()
    paper_env = (root / "deploy" / "paper.env.example").read_text()

    for setting in (
        "RISK_PER_TRADE=0.0125",
        "DAILY_RISK_LIMIT=0.03",
        "DAILY_REALIZED_LOSS_LIMIT=0.03",
        "DAILY_EQUITY_DRAWDOWN_LIMIT=0.03",
        "MAX_ENTRY_SLIPPAGE_PCT=0.5",
        "EXTENDED_HOURS_ENTRIES_ENABLED=false",
        "RECOVERY_GRACE_SECONDS=120",
        "PROTECTION_INCIDENT_GRACE_SECONDS=300",
        "MAX_EXPOSURE=0.075",
        "MAX_POSITION_EXPOSURE=0.03",
    ):
        assert setting in script
        assert setting in paper_env


def test_backup_script_uses_aws_cli_v1_compatible_pager_setting():
    script = (
        Path(__file__).resolve().parents[1] / "deploy" / "backup-postgres.sh"
    ).read_text()

    assert "AWS_PAGER=" in script
    assert "--no-cli-pager" not in script


def test_tailscale_rsync_ssh_translates_openssh_login(tmp_path):
    """rsync's -l syntax must reach tailscale ssh as user@host."""
    capture = tmp_path / "arguments.json"
    fake_tailscale = tmp_path / "tailscale"
    fake_tailscale.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['TAILSCALE_ARGUMENTS'], 'w') as output:\n"
        "    json.dump(sys.argv[1:], output)\n"
    )
    fake_tailscale.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    env["TAILSCALE_ARGUMENTS"] = str(capture)
    adapter = Path(__file__).resolve().parents[1] / "deploy" / "tailscale-rsync-ssh.sh"

    subprocess.run(
        [
            str(adapter),
            "-l",
            "ubuntu",
            "ai-trader-paper",
            "rsync",
            "--server",
            "--sender",
            "-vlogDtpr",
            ".",
            "/opt/ai-trader/app/",
        ],
        check=True,
        env=env,
    )

    assert json.loads(capture.read_text()) == [
        "ssh",
        "ubuntu@ai-trader-paper",
        "rsync",
        "--server",
        "--sender",
        "-vlogDtpr",
        ".",
        "/opt/ai-trader/app/",
    ]


def test_tailscale_serve_retries_until_the_node_is_ready(tmp_path):
    calls = tmp_path / "serve-calls"
    state = tmp_path / "attempt"
    fake_tailscale = tmp_path / "tailscale"
    fake_tailscale.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' \"$*\" >> \"$TAILSCALE_CALLS\"\n"
        "count=0\n"
        "test ! -f \"$TAILSCALE_ATTEMPT\" || count=$(cat \"$TAILSCALE_ATTEMPT\")\n"
        "count=$((count + 1))\n"
        "printf '%s\\n' \"$count\" > \"$TAILSCALE_ATTEMPT\"\n"
        "if [ \"$1 $2\" = 'serve --bg' ] && [ \"$count\" -lt 3 ]; then\n"
        "  echo 'unexpected state: NoState' >&2\n"
        "  exit 1\n"
        "fi\n"
    )
    fake_tailscale.chmod(0o755)
    fake_sleep = tmp_path / "sleep"
    fake_sleep.write_text("#!/bin/sh\nexit 0\n")
    fake_sleep.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    env["TAILSCALE_CALLS"] = str(calls)
    env["TAILSCALE_ATTEMPT"] = str(state)
    launcher = Path(__file__).resolve().parents[1] / "deploy" / "tailscale-serve.sh"

    subprocess.run([str(launcher)], check=True, env=env)

    configure = "serve --bg --https=443 http://127.0.0.1:8000"
    assert calls.read_text().splitlines() == [configure, configure, configure, "serve status"]


def test_serve_recovery_launcher_is_shared_by_bootstrap_and_deploy():
    root = Path(__file__).resolve().parents[1]
    unit = (root / "deploy" / "tailscale-serve.service").read_text()
    deploy = (root / "deploy" / "deploy.sh").read_text()
    compute = (root / "infra" / "compute.tf").read_text()
    cloud_init = (root / "infra" / "templates" / "cloud-init.yaml.tftpl").read_text()

    assert "ExecStart=/usr/local/sbin/ai-trader-tailscale-serve" in unit
    assert "tailscale-serve.sh /usr/local/sbin/ai-trader-tailscale-serve" in deploy
    assert 'tailscale_serve_unit   = file("${path.module}/../deploy/tailscale-serve.service")' in compute
    assert 'tailscale_serve_script = file("${path.module}/../deploy/tailscale-serve.sh")' in compute
    assert "content: ${jsonencode(tailscale_serve_unit)}" in cloud_init
    assert "content: ${jsonencode(tailscale_serve_script)}" in cloud_init
