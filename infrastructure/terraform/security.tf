resource "aws_security_group" "api" {
  name        = "${var.project_name}-sg"
  description = "Restrict API access to approved IP addresses"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "API access from Wafae"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = [var.allowed_ip_cidr]
  }

  egress {
    description = "Allow outbound traffic"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  tags = {
    Name        = "MLOps-Based-Customer-Purchase-Prediction-security-group"
    Project     = "MLOps-Based-Customer-Purchase-Prediction"
    ManagedBy   = "Terraform"
    Environment = "Demo"
  }
}
