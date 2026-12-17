output "instance_id" {
  description = "OCID of the paper-trading VM."
  value       = oci_core_instance.this.id
}

output "instance_public_ip" {
  description = "Public IP for restricted initial SSH only; no dashboard ports are public."
  value       = oci_core_instance.this.public_ip
}

output "initial_ssh_command" {
  description = "Initial SSH command using the configured administrator CIDR."
  value       = var.enable_public_ssh ? "ssh ubuntu@${oci_core_instance.this.public_ip}" : "Public SSH disabled; use: tailscale ssh ubuntu@${var.tailscale_hostname}"
}

output "deploy_host" {
  description = "MagicDNS hostname for Tailscale-based application deployment."
  value       = var.tailscale_hostname
}

output "dashboard_instructions" {
  description = "The application dashboard is never publicly exposed."
  value       = "After application deployment, run 'tailscale serve status' on the VM and open the listed tailnet HTTPS URL ending in /dashboard."
}

output "state_backend" {
  description = "Values for backend.hcl when migrating local state to the native OCI backend."
  value = {
    bucket    = oci_objectstorage_bucket.state.name
    namespace = oci_objectstorage_bucket.state.namespace
    region    = var.region
    key       = "paper/terraform.tfstate"
  }
}

output "backup_bucket" {
  description = "Private bucket used by the instance-principal PostgreSQL backup timer."
  value       = oci_objectstorage_bucket.backups.name
}
