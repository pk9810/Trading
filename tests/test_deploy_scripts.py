import json
import os
import subprocess
from pathlib import Path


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
