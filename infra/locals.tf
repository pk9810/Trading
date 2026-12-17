locals {
  environment = "paper"

  common_tags = [
    var.project_name,
    local.environment,
    "terraform",
  ]
}
