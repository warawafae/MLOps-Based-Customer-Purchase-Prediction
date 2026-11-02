
resource "aws_ecs_cluster" "main" {
  name = "${var.project_name}-cluster"

  tags = {
    Project   = "MLOps-Based-Customer-Purchase-Prediction"
    ManagedBy = "Terraform"
  }
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${var.project_name}"
  retention_in_days = 7

  tags = {
    Project   = "MLOps-Based-Customer-Purchase-Prediction"
    ManagedBy = "Terraform"
  }
}

resource "aws_ecs_task_definition" "api" {
  family                   = "${var.project_name}-task"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "256"
  memory                   = "1024"
  execution_role_arn       = var.ecs_execution_role_arn

  container_definitions = jsonencode([
    {
      name      = "purchase-intention-api"
      image     = var.container_image
      essential = true

      portMappings = [
        {
          containerPort = 8000
          protocol      = "tcp"
        }
      ]

      repositoryCredentials = {
        credentialsParameter = var.ghcr_secret_arn
      }

      secrets = [
        {
          name      = "MLFLOW_TRACKING_URI"
          valueFrom = "${var.mlflow_secret_arn}:MLFLOW_TRACKING_URI::"
        },
        {
          name      = "MLFLOW_TRACKING_USERNAME"
          valueFrom = "${var.mlflow_secret_arn}:MLFLOW_TRACKING_USERNAME::"
        },
        {
          name      = "MLFLOW_TRACKING_PASSWORD"
          valueFrom = "${var.mlflow_secret_arn}:MLFLOW_TRACKING_PASSWORD::"
        }
      ]

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.api.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "api"
        }
      }
    }
  ])

  tags = {
    Project   = "MLOps-Based-Customer-Purchase-Prediction"
    ManagedBy = "Terraform"
  }
}

resource "aws_ecs_service" "api" {
  name            = "${var.project_name}-service"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = 1
  launch_type     = "FARGATE"

  network_configuration {
    subnets = [
      aws_subnet.public[0].id,
      aws_subnet.public[1].id
    ]

    security_groups  = [aws_security_group.api.id]
    assign_public_ip = true
  }

  tags = {
    Project     = "MLOps-Based-Customer-Purchase-Prediction"
    ManagedBy   = "Terraform"
    Environment = "Demo"
  }
}
