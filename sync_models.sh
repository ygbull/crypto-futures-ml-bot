#!/bin/bash
set -euo pipefail

SERVER="${DEPLOY_SERVER:-ubuntu@YOUR_EC2_IP}"
REMOTE_DIR="/home/ubuntu/crypto_trading"

echo "=== Syncing models to ${SERVER} ==="

rsync -avz --progress \
    --include='*.joblib' \
    --include='*.meta.json' \
    --include='best_params.json' \
    --exclude='*' \
    ./models/ "${SERVER}:${REMOTE_DIR}/models/"

echo "=== Models synced. Restarting bot ==="
ssh "$SERVER" "cd ${REMOTE_DIR} && docker compose restart"

echo "=== Done ==="