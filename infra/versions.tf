terraform {
  required_version = ">= 1.9.2, < 2.0.0"

  required_providers {
    digitalocean = {
      source  = "digitalocean/digitalocean"
      version = "~> 2.112"
    }
    tailscale = {
      source  = "tailscale/tailscale"
      version = "~> 0.29"
    }
  }
}

provider "digitalocean" {
  # Use DIGITALOCEAN_TOKEN in the administrator shell. Never put the token in
  # tfvars, Terraform files, cloud-init, GitHub application secrets, or images.
}

provider "tailscale" {
  # Use TAILSCALE_OAUTH_CLIENT_ID and TAILSCALE_OAUTH_CLIENT_SECRET.
  # Never put OAuth secrets in tfvars, Terraform files, or cloud-init.
  tailnet = var.tailnet != "" ? var.tailnet : null
}
