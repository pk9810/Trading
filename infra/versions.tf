terraform {
  required_version = ">= 1.9.2, < 2.0.0"

  required_providers {
    oci = {
      source  = "oracle/oci"
      version = "~> 9.16"
    }
    tailscale = {
      source  = "tailscale/tailscale"
      version = "~> 0.29"
    }
  }
}

provider "oci" {
  region              = var.region
  config_file_profile = var.oci_config_profile
}

provider "tailscale" {
  # Use TAILSCALE_OAUTH_CLIENT_ID and TAILSCALE_OAUTH_CLIENT_SECRET.
  # Never put OAuth secrets in tfvars, Terraform files, or cloud-init.
  tailnet = var.tailnet != "" ? var.tailnet : null
}
