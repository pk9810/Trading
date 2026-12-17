output "droplet_id" {
  description = "DigitalOcean ID of the paper-trading droplet."
  value       = digitalocean_droplet.this.id
}

output "instance_public_ip" {
  description = "Public IPv4 for restricted initial SSH only; no dashboard ports are public."
  value       = digitalocean_droplet.this.ipv4_address
}

output "droplet_monthly_price_usd" {
  description = "DigitalOcean-reported monthly droplet price, excluding tax and any non-droplet charges."
  value       = digitalocean_droplet.this.price_monthly
}

output "initial_ssh_command" {
  description = "Initial SSH command using the configured administrator CIDR."
  value       = var.enable_public_ssh ? "ssh ubuntu@${digitalocean_droplet.this.ipv4_address}" : "Public SSH disabled; use: tailscale ssh ubuntu@${var.tailscale_hostname}"
}

output "deploy_host" {
  description = "MagicDNS hostname for Tailscale-based application deployment."
  value       = var.tailscale_hostname
}

output "dashboard_instructions" {
  description = "The application dashboard is never publicly exposed."
  value       = "After application deployment, run 'tailscale serve status' on the VM and open the listed tailnet HTTPS URL ending in /dashboard."
}
