#!/usr/bin/env bash
# Run a command detached from the terminal: it keeps running after the terminal or the session is closed.
#
#   scripts/run_detached.sh <name> <command> [args...]
#
#   logs/<name>.log      output of the command (appended)
#   logs/<name>.pid      PID of the detached process group
#   logs/<name>.status   exit code, written when the command ends
#
# Follow:  tail -f logs/<name>.log
# Stop:    kill -TERM -- -$(cat logs/<name>.pid)     (the extraction stops cleanly and can be resumed)
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { echo "usage: $0 <name> <command> [args...]" >&2; exit 2; }
name="$1"; shift
mkdir -p logs
if [ -f "logs/$name.pid" ] && kill -0 "$(cat "logs/$name.pid")" 2>/dev/null; then
    echo "$name is already running (PID $(cat "logs/$name.pid")); log: logs/$name.log" >&2
    exit 1
fi
rm -f "logs/$name.status"
echo "=== $(date -u '+%F %T UTC') start: $*" >> "logs/$name.log"
# shellcheck disable=SC2016
setsid nohup bash -c '"$@" >> "logs/$0.log" 2>&1; echo $? > "logs/$0.status"' "$name" "$@" < /dev/null > /dev/null 2>&1 &
echo $! > "logs/$name.pid"
echo "$name started detached (PID $!); log: logs/$name.log"
