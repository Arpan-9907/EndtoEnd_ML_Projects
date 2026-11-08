#!/bin/bash
# ==============================================================================
# Automated AWS EC2 Docker Deployment Script
# Project: Customer Categorizer
# ==============================================================================
set -e

echo "=== 1. Updating System & Dependencies ==="
sudo apt-get update -y
sudo apt-get install -y docker.io git

echo "=== 2. Starting Docker Service ==="
sudo systemctl start docker
sudo systemctl enable docker

# Allow current user to run docker without sudo
sudo usermod -aG docker $USER || true

echo "=== 3. Checking for .env configuration ==="
if [ ! -f .env ]; then
    echo "⚠️ Warning: .env file not found!"
    echo "Creating .env template from .env.example..."
    cp .env.example .env
    echo "Please edit .env with your actual credentials before continuing."
    exit 1
fi

echo "=== 4. Building Production Docker Image ==="
sudo docker build -t customer-categorizer:latest .

echo "=== 5. Stopping Any Existing Container ==="
sudo docker stop customer-service 2>/dev/null || true
sudo docker rm customer-service 2>/dev/null || true

echo "=== 6. Launching New Container ==="
sudo docker run -d \
    -p 5000:5000 \
    --name customer-service \
    --restart always \
    --env-file .env \
    customer-categorizer:latest

echo "=== 7. Verifying Deployment ==="
sudo docker ps | grep customer-service

echo ""
echo "=================================================================="
echo "🎉 Deployment successful!"
echo "👉 App is running at: http://$(curl -s ifconfig.me):5000/"
echo "👉 Trigger training:  http://$(curl -s ifconfig.me):5000/train"
echo "=================================================================="
