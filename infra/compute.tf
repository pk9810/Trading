data "oci_identity_availability_domains" "this" {
  compartment_id = var.tenancy_ocid
}

data "oci_core_images" "ubuntu" {
  compartment_id           = var.compartment_ocid
  operating_system         = "Canonical Ubuntu"
  operating_system_version = "24.04"
  shape                    = local.shape
  sort_by                  = "TIMECREATED"
  sort_order               = "DESC"
}

resource "oci_core_instance" "this" {
  compartment_id      = var.compartment_ocid
  availability_domain = local.availability_domain
  display_name        = "${var.project_name}-paper"
  hostname_label      = var.tailscale_hostname
  shape               = local.shape
  freeform_tags       = local.common_tags

  shape_config {
    ocpus         = var.instance_ocpus
    memory_in_gbs = var.instance_memory_gbs
  }

  source_details {
    source_type             = "image"
    source_id               = data.oci_core_images.ubuntu.images[0].id
    boot_volume_size_in_gbs = var.boot_volume_gbs
  }

  create_vnic_details {
    display_name     = "${var.project_name}-paper-vnic"
    subnet_id        = oci_core_subnet.public.id
    assign_public_ip = true
    hostname_label   = var.tailscale_hostname
    nsg_ids          = [oci_core_network_security_group.this.id]
  }

  instance_options {
    are_legacy_imds_endpoints_disabled = true
  }

  agent_config {
    is_monitoring_disabled = false
  }

  # Selecting the newest Ubuntu image must not unexpectedly replace a running
  # trading VM. Rebuild explicitly with the runbook's -replace procedure.
  lifecycle {
    ignore_changes = [source_details[0].source_id]
  }

  metadata = {
    ssh_authorized_keys = var.ssh_public_key
    user_data = base64encode(templatefile("${path.module}/templates/cloud-init.yaml.tftpl", {
      ssh_admin_cidr     = var.ssh_admin_cidr
      tailscale_auth_key = tailscale_tailnet_key.bootstrap.key
      tailscale_hostname = var.tailscale_hostname
      backup_bucket      = oci_objectstorage_bucket.backups.name
      oci_cli_version    = var.oci_cli_version
    }))
  }
}
