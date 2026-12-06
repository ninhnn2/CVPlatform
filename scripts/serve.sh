#!/usr/bin/env bash
# Start / stop / restart the platform on this machine (127.0.0.1 only).
#   scripts/serve.sh start|stop|restart|status     PORT=8000 by default
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"
PIDFILE="storage/logs/server.pid"
mkdir -p storage/logs

running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

stop() {
    if running; then
        kill "$(cat "$PIDFILE")"
        for _ in $(seq 50); do running || break; sleep 0.1; done
    fi
    rm -f "$PIDFILE"
}

start() {
    if running; then echo "already running (pid $(cat "$PIDFILE"))"; return; fi
    PYTHONPATH=. nohup .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port "$PORT" \
        > storage/logs/server.log 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 100); do
        curl -fs "http://127.0.0.1:$PORT/api/system/health" > /dev/null 2>&1 && { echo "http://127.0.0.1:$PORT (pid $(cat "$PIDFILE"))"; return; }
        running || { echo "server exited; see storage/logs/server.log" >&2; tail -5 storage/logs/server.log >&2; exit 1; }
        sleep 0.2
    done
    echo "server did not answer within 20 s; see storage/logs/server.log" >&2; exit 1
}

case "${1:-start}" in
    start) start ;;
    stop) stop; echo stopped ;;
    restart) stop; start ;;
    status) if running; then echo "running (pid $(cat "$PIDFILE"))"; else echo "not running"; fi ;;
    *) echo "usage: $0 start|stop|restart|status" >&2; exit 2 ;;
esac
