resource "tailscale_acl" "this" {
  # This resource owns the complete tailnet policy. Import the existing policy
  # before apply, or use a dedicated tailnet. See docs/deployment-digitalocean.md.
  acl = jsonencode({
    tagOwners = {
      "tag:ai-trader" = ["autogroup:admin", "autogroup:owner"]
      "tag:ci"        = ["autogroup:admin", "autogroup:owner"]
    }
    grants = [
      {
        src = ["autogroup:member"]
        dst = ["tag:ai-trader"]
        ip  = ["443"]
      },
      {
        src = ["autogroup:admin", "autogroup:owner"]
        dst = ["tag:ai-trader"]
        ip  = ["22"]
      },
      {
        src = ["tag:ci"]
        dst = ["tag:ai-trader"]
        ip  = ["22"]
      }
    ]
    ssh = [
      {
        action      = "check"
        checkPeriod = "12h"
        src         = ["autogroup:admin", "autogroup:owner"]
        dst         = ["tag:ai-trader"]
        users       = ["ubuntu"]
      },
      {
        action = "accept"
        src    = ["tag:ci"]
        dst    = ["tag:ai-trader"]
        users  = ["ubuntu"]
      }
    ]
    tests = [
      {
        src    = "tag:ci"
        accept = ["tag:ai-trader:22"]
        deny   = ["tag:ai-trader:443", "tag:ai-trader:5432", "tag:ai-trader:6379"]
      }
    ]
  })

  overwrite_existing_content = var.tailscale_acl_overwrite_existing
  reset_acl_on_destroy       = false
}

resource "tailscale_dns_preferences" "this" {
  magic_dns = true
}

resource "tailscale_tailnet_settings" "this" {
  # Serve terminates tailnet-only HTTPS. This is not Tailscale Funnel.
  # Certificate Transparency publishes the machine and tailnet DNS names.
  https_enabled = true
}

resource "tailscale_tailnet_key" "bootstrap" {
  description         = "${var.project_name} one-time VM bootstrap"
  reusable            = false
  ephemeral           = false
  preauthorized       = true
  expiry              = 3600
  recreate_if_invalid = "never"
  tags                = ["tag:ai-trader"]

  depends_on = [
    tailscale_acl.this,
    tailscale_tailnet_settings.this,
  ]
}
