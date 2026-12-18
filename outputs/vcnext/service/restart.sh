#!/usr/bin/env bash
# Restart the service without pkill: a -f pattern wide enough to match uvicorn is also
# wide enough to match the restarting shell's own command line, which kills the restart.
set -u
cd "$(dirname "$0")/.."
PIDFILE=logs/service.pid
[ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null; sleep 1
setsid nohup python3 -W ignore -m uvicorn service.app:app \
  --host 127.0.0.1 --port "${PORT:-8077}" > logs/service.log 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "started pid $(cat "$PIDFILE") on port ${PORT:-8077}"
