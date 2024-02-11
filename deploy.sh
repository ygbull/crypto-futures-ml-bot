#!/bin/bash
set -euo pipefail

SERVER="${DEPLOY_SERVER:-ubuntu@YOUR_EC2_IP}"
REMOTE_DIR="/home/ubuntu/crypto_trading"

echo "=== Deploying crypto trading bot to ${SERVER} ==="

# 0. Pre-check: verify server is reachable
if ! ssh -o ConnectTimeout=10 "$SERVER" "echo ok" >/dev/null 2>&1; then
    echo "ERROR: Cannot reach ${SERVER}"
    exit 1
fi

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
    --exclude='prepared/' \
    --exclude='catboost_info/' \
    ./ "${SERVER}:${REMOTE_DIR}/"

echo "=== Code synced ==="

# 2. Rebuild and restart
ssh "$SERVER" "cd ${REMOTE_DIR} && docker compose up -d --build"

echo "=== Bot restarted ==="

# 3. Verify containers are running
sleep 5
ssh "$SERVER" "cd ${REMOTE_DIR} && docker compose ps --format 'table {{.Name}}\t{{.Status}}'"

# 4. Show recent logs
ssh "$SERVER" "docker logs crypto-bot --tail 20"