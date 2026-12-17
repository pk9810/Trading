variable "project_name" {
  description = "Lowercase resource-name prefix."
  type        = string
  default     = "ai-trader"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,28}[a-z0-9]$", var.project_name))
    error_message = "Use 3-30 lowercase letters, digits, or internal hyphens."
  }
}

variable "tenancy_ocid" {
  description = "OCI tenancy OCID. This is an identifier, not a credential."
  type        = string

  validation {
    condition     = startswith(var.tenancy_ocid, "ocid1.tenancy.")
    error_message = "Enter a valid tenancy OCID."
  }
}

variable "compartment_ocid" {
  description = "Compartment in which compute, networking, and storage are created."
  type        = string

  validation {
    condition     = startswith(var.compartment_ocid, "ocid1.compartment.") || startswith(var.compartment_ocid, "ocid1.tenancy.")
    error_message = "Enter a compartment OCID or the tenancy OCID for the root compartment."
  }
}

variable "region" {
  description = "OCI home region. Always Free resources must be created here."
  type        = string
}

variable "oci_config_profile" {
  description = "Profile in ~/.oci/config used by the OCI provider."
  type        = string
  default     = "DEFAULT"
}

variable "tailnet" {
  description = "Tailnet ID. Leave empty to use the tailnet owning the OAuth credentials."
  type        = string
  default     = ""
}

variable "ssh_public_key" {
  description = "Public key(s) for the ubuntu user. Private keys belong only on your device/in CI secrets."
  type        = string

  validation {
    condition     = can(regex("ssh-(ed25519|rsa|ecdsa-sha2-nistp256)", var.ssh_public_key))
    error_message = "Provide at least one valid SSH public key."
  }
}

variable "ssh_admin_cidr" {
  description = "Single administrator CIDR allowed to reach public SSH, normally your-IP/32."
  type        = string

  validation {
    condition     = can(cidrnetmask(var.ssh_admin_cidr)) && can(regex("/32$", var.ssh_admin_cidr)) && !strcontains(var.ssh_admin_cidr, ":")
    error_message = "Enter one administrator IPv4 address in /32 form, not a public or IPv6 range."
  }
}

variable "enable_public_ssh" {
  description = "Keep the initial administrator-CIDR SSH rule. Set false only after Tailscale SSH and OCI recovery are verified."
  type        = bool
  default     = true
}

variable "availability_domain" {
  description = "Optional AD name. Empty selects the first AD; set another if A1 capacity is unavailable."
  type        = string
  default     = ""
}

variable "instance_ocpus" {
  description = "A1 OCPUs. Conservatively capped for this deployment; other A1 usage counts against the Always Free allowance."
  type        = number
  default     = 2

  validation {
    condition     = var.instance_ocpus >= 1 && var.instance_ocpus <= 2
    error_message = "This configuration intentionally permits only 1-2 OCPUs."
  }
}

variable "instance_memory_gbs" {
  description = "A1 memory. Capped at the current Always Free total."
  type        = number
  default     = 6

  validation {
    condition     = var.instance_memory_gbs >= 4 && var.instance_memory_gbs <= 12
    error_message = "Use 4-12 GB for this deployment."
  }
}

variable "boot_volume_gbs" {
  description = "Boot volume size within the current 200 GB Always Free block-storage allowance."
  type        = number
  default     = 50

  validation {
    condition     = var.boot_volume_gbs >= 50 && var.boot_volume_gbs <= 200
    error_message = "Use 50-200 GB."
  }
}

variable "tailscale_hostname" {
  description = "Tailscale machine and MagicDNS hostname."
  type        = string
  default     = "ai-trader-paper"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{0,62}$", var.tailscale_hostname))
    error_message = "Enter a valid lowercase DNS hostname."
  }
}

variable "tailscale_acl_overwrite_existing" {
  description = "Allow Terraform to replace the entire tailnet policy without import. Prefer importing it first."
  type        = bool
  default     = false
}

variable "state_bucket_name" {
  description = "Private, versioned bucket used when migrating to the OCI Terraform backend."
  type        = string
  default     = "ai-trader-paper-state"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$", var.state_bucket_name))
    error_message = "Use 3-63 lowercase letters, digits, or internal hyphens."
  }
}

variable "backup_bucket_name" {
  description = "Private Object Storage bucket for PostgreSQL backups."
  type        = string
  default     = "ai-trader-paper-backups"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$", var.backup_bucket_name))
    error_message = "Use 3-63 lowercase letters, digits, or internal hyphens."
  }
}

variable "backup_retention_days" {
  description = "Days to retain PostgreSQL objects in OCI Object Storage."
  type        = number
  default     = 30

  validation {
    condition     = var.backup_retention_days >= 7 && var.backup_retention_days <= 365
    error_message = "Use a retention period from 7 to 365 days."
  }
}

variable "oci_cli_version" {
  description = "Pinned OCI CLI version installed for instance-principal backups."
  type        = string
  default     = "3.99.0"
}
