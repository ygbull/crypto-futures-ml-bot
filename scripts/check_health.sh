#!/bin/bash
# Cron health check — add to /etc/cron.d/bot-health:
#   */10 * * * * ubuntu /home/ubuntu/crypto_trading/scripts/check_health.sh

WEBHOOK_URL="${DISCORD_WEBHOOK_URL:-}"

STATUS=$(docker inspect --format='{{.State.Health.Status}}' crypto-bot 2>/dev/null || echo "not_found")

if [ "$STATUS" != "healthy" ]; then
    MSG="ALERT: crypto-bot is ${STATUS} on $(hostname) at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "$MSG"

    if [ -n "$WEBHOOK_URL" ]; then
        curl -s -X POST "$WEBHOOK_URL" \
            -H "Content-Type: application/json" \
            -d "{\"content\": \"$MSG\"}"
    fi
fi