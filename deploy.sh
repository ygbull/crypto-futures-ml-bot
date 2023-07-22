#!/bin/bash
set -euo pipefail

SERVER="${DEPLOY_SERVER:-ubuntu@YOUR_EC2_IP}"
REMOTE_DIR="/home/ubuntu/crypto_trading"

echo "=== Deploying crypto trading bot to ${SERVER} ==="

# 1. Sync code (excludes models, cache, secrets, git)
rsync -avz --delete \
    --exclude='.git' \
    --exclude='.env*' \
    --exclude='cache/' \
    --exclude='logs/' \
    --exclude='models/' \
    --exclude='__pycache__' \
    --exclude='.idea' \
    --exclude='tests/' \
    ./ "${SERVER}:${REMOTE_DIR}/"

echo "=== Code synced ==="

# 2. Rebuild and restart
ssh "$SERVER" "cd ${REMOTE_DIR} && docker compose up -d --build"

echo "=== Bot restarted ==="

# 3. Show recent logs
ssh "$SERVER" "docker logs crypto-bot --tail 20"