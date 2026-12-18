resource "tailscale_acl" "this" {
  # This resource owns the complete tailnet policy. Import the existing policy
  # before apply, or use a dedicated tailnet. See docs/deployment-digitalocean.md.
  acl = jsonencode({
    tagOwners = {
      "tag:ai-trader" = ["autogroup:admin", "autogroup:owner"]
      "tag:ci"        = ["autogroup:admin", "autogroup:owner"]
    }
    grants = [
      # Preserve this personal tailnet's existing default permit. Removing it
      # could disconnect unrelated devices. The dedicated rules below document
      # the application paths; public ingress remains denied by the cloud firewall.
      {
        src = ["*"]
        dst = ["*"]
        ip  = ["*"]
      },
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
      # Preserve the existing personal-tailnet self-SSH rule.
      {
        action = "check"
        src    = ["autogroup:member"]
        dst    = ["autogroup:self"]
        users  = ["autogroup:nonroot", "root"]
      },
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
        # Do not add deny expectations while the preserved default grant above
        # deliberately permits the existing tailnet's general connectivity.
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
