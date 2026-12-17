variable "project_name" {
  description = "Lowercase resource-name prefix."
  type        = string
  default     = "ai-trader"

  validation {
    condition     = can(regex("^[a-z0-9][a-z0-9-]{1,28}[a-z0-9]$", var.project_name))
    error_message = "Use 3-30 lowercase letters, digits, or internal hyphens."
  }
}

variable "region" {
  description = "DigitalOcean region for the paper-trading droplet."
  type        = string
  default     = "lon1"

  validation {
    condition     = can(regex("^[a-z]{3}[0-9]$", var.region))
    error_message = "Enter a DigitalOcean region slug such as lon1, nyc3, or fra1."
  }
}

variable "droplet_size" {
  description = "Allowed paper droplet sizes. The default is the published $12/month 2 GB plan; 4 GB costs more."
  type        = string
  default     = "s-1vcpu-2gb"

  validation {
    condition     = contains(["s-1vcpu-2gb", "s-2vcpu-4gb"], var.droplet_size)
    error_message = "Use s-1vcpu-2gb or deliberately upgrade to s-2vcpu-4gb after reviewing current pricing."
  }
}

variable "tailnet" {
  description = "Tailnet ID. Leave empty to use the tailnet owning the OAuth credentials."
  type        = string
  default     = ""
}

variable "ssh_public_key" {
  description = "One public key for the ubuntu user. The private key belongs only on your administrator device."
  type        = string

  validation {
    condition     = can(regex("^ssh-(ed25519|rsa|ecdsa-sha2-nistp256) [A-Za-z0-9+/=]+( [^\r\n]*)?$", var.ssh_public_key))
    error_message = "Provide one valid single-line SSH public key."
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
  description = "Keep the initial administrator-CIDR SSH rule. Set false only after Tailscale SSH and DigitalOcean console recovery are verified."
  type        = bool
  default     = true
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
  description = "Allow Terraform to replace the entire tailnet policy without import. Prefer importing and merging it first."
  type        = bool
  default     = false
}

variable "swap_size_gbs" {
  description = "Emergency swap for the small droplet. Swap reduces OOM risk but is not extra RAM."
  type        = number
  default     = 2

  validation {
    condition     = var.swap_size_gbs >= 2 && var.swap_size_gbs <= 4 && floor(var.swap_size_gbs) == var.swap_size_gbs
    error_message = "Use a whole-number swap size from 2 to 4 GB."
  }
}

variable "aws_cli_version" {
  description = "Pinned AWS CLI v1 version used for Backblaze B2 S3-compatible backups."
  type        = string
  default     = "1.46.3"

  validation {
    condition     = can(regex("^1\\.[0-9]+\\.[0-9]+$", var.aws_cli_version))
    error_message = "Enter a pinned AWS CLI v1 semantic version."
  }
}
