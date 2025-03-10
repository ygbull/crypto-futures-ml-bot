#!/bin/bash
set -euo pipefail

# Weekly data preparation + GitHub Actions training trigger.
# Cron: 0 4 * * 0 /home/ubuntu/crypto_trading/scripts/weekly_prepare.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

# Prevent concurrent runs (manual trigger while cron is running)
LOCKFILE="/tmp/weekly_prepare.lock"
exec 200>"$LOCKFILE"
flock -n 200 || { echo "Already running, exiting."; exit 0; }

# shellcheck source=/dev/null
source .env.cron

mkdir -p logs
exec >> logs/prepare_cron.log 2>&1
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') Starting weekly prepare ==="

notify() {
    echo "  $1"
    if [ -n "${DISCORD_WEBHOOK_URL:-}" ]; then
        curl -sf -m 5 -H "Content-Type: application/json" \
            -d "{\"content\": \"[RETRAIN] $1\"}" \
            "$DISCORD_WEBHOOK_URL" || true
    fi
}

# Run prepare.py in a temporary container using the trading-bot image.
# Mounts the full repo so prepare.py, training/, config.py etc. are available.
# Shares cache/ and prepared/ volumes with the host.
RUN="docker compose run --rm -T --no-deps -e CACHE_ONLY=0 \
    -v ${SCRIPT_DIR}:/app \
    -w /app \
    trading-bot"

# 1. Fetch + prepare data
if ! $RUN python prepare.py; then
    notify "FAILED: prepare.py exited with error. Check logs/prepare_cron.log."
    exit 1
fi

# 2. Validate prepared data
if ! $RUN python prepare.py --validate-only; then
    notify "FAILED: prepared data validation failed (stale/missing/incomplete)."
    exit 1
fi

# 3. Trigger GitHub Actions
if ! curl -sf -X POST \
    -H "Accept: application/vnd.github+json" \
    -H "Authorization: token ${GITHUB_PAT}" \
    "https://api.github.com/repos/${GITHUB_REPO}/dispatches" \
    -d '{"event_type": "weekly-train"}'; then
    notify "Prepare succeeded but FAILED to trigger GH Actions. Trigger manually."
    exit 1
fi

echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') Done. GH Actions triggered. ==="