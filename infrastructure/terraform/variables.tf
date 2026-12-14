variable "aws_region" {
  description = "AWS region for the deployment"
  type        = string
  default     = "eu-north-1"
}

variable "project_name" {
  description = "Name of the application"
  type        = string
  default     = "purchase-intention-api"
}

variable "container_image" {
  description = "Private GHCR image to deploy"
  type        = string
  default     = "ghcr.io/warawafae/purchase-intention-api:sha-d2ed347"
}

variable "ghcr_secret_arn" {
  description = "ARN du secret Secrets Manager contenant les identifiants GHCR"
  type        = string
  sensitive   = true
}

variable "ecs_execution_role_arn" {
  description = "ARN du rôle IAM d'exécution ECS"
  type        = string
}

variable "mlflow_secret_arn" {
  description = "ARN du secret contenant les variables MLflow"
  type        = string
  sensitive   = true
}

variable "allowed_ip_cidr" {
  description = "Public IP address authorized to access the API"
  type        = string
}
