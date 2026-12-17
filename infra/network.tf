resource "digitalocean_firewall" "this" {
  name        = "${var.project_name}-paper"
  droplet_ids = [digitalocean_droplet.this.id]

  dynamic "inbound_rule" {
    for_each = var.enable_public_ssh ? [var.ssh_admin_cidr] : []
    content {
      protocol         = "tcp"
      port_range       = "22"
      source_addresses = [inbound_rule.value]
    }
  }

  # Outbound access is required for package updates, Alpaca paper, Callosum,
  # Backblaze B2, and Tailscale. No public listener is created by these rules.
  outbound_rule {
    protocol              = "tcp"
    port_range            = "1-65535"
    destination_addresses = ["0.0.0.0/0", "::/0"]
  }

  outbound_rule {
    protocol              = "udp"
    port_range            = "1-65535"
    destination_addresses = ["0.0.0.0/0", "::/0"]
  }

  outbound_rule {
    protocol              = "icmp"
    destination_addresses = ["0.0.0.0/0", "::/0"]
  }

  # Deliberately no inbound rules for 80, 443, 8000, 5432, or 6379.
  # Tailscale uses outbound connectivity; Serve is available only in the tailnet.
}
