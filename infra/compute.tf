resource "digitalocean_tag" "this" {
  for_each = toset(local.common_tags)
  name     = each.value
}

resource "digitalocean_ssh_key" "this" {
  # The fingerprint-derived suffix lets a replacement key be created before the
  # old key is removed. Changing it also forces intentional droplet replacement.
  name       = "${var.project_name}-paper-${substr(sha256(var.ssh_public_key), 0, 8)}"
  public_key = var.ssh_public_key

  lifecycle {
    create_before_destroy = true
  }
}

resource "digitalocean_droplet" "this" {
  image             = "ubuntu-24-04-x64"
  name              = "${var.project_name}-paper"
  region            = var.region
  size              = var.droplet_size
  backups           = false # Application-consistent PostgreSQL dumps go to B2.
  monitoring        = true
  ipv6              = false
  droplet_agent     = true
  graceful_shutdown = true
  ssh_keys          = [digitalocean_ssh_key.this.fingerprint]
  tags              = [for tag in digitalocean_tag.this : tag.id]
  resize_disk       = false
  public_networking = true # Needed for outbound APIs; cloud firewall denies unsolicited ingress.

  user_data = templatefile("${path.module}/templates/cloud-init.yaml.tftpl", {
    enable_public_ssh      = var.enable_public_ssh
    ssh_admin_cidr         = var.ssh_admin_cidr
    ssh_public_key         = var.ssh_public_key
    swap_size_gbs          = var.swap_size_gbs
    tailscale_auth_key     = tailscale_tailnet_key.bootstrap.key
    tailscale_hostname     = var.tailscale_hostname
    aws_cli_version        = var.aws_cli_version
    tailscale_serve_unit   = file("${path.module}/../deploy/tailscale-serve.service")
    tailscale_serve_script = file("${path.module}/../deploy/tailscale-serve.sh")
  })

  # Image and cloud-init changes must not unexpectedly replace a running VM.
  # SSH-key changes still force replacement. Applying new cloud-init requires
  # the runbook's explicit droplet + single-use Tailscale key replacement.
  lifecycle {
    ignore_changes = [image, user_data]
  }
}
