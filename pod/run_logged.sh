#!/usr/bin/env bash
# Run ON the pod. Runs any command with a log file that says what ran, when it started and ended, and the exit code.
# Usage:  bash pod/run_logged.sh <name> <command...>      e.g.  bash pod/run_logged.sh export_c17b python src/export_onnx.py ...
# Detached (survives a dropped ssh):  (setsid nohup bash pod/run_logged.sh <name> <command...> > /dev/null 2>&1 < /dev/null &)
# Log: logs/<name>.log (latest run overwrites); follow it with  tail -f logs/<name>.log
# The pod's environment file resets PATH, so it is loaded first and the venv activated after it.
cd "$(dirname "$0")/.."
mkdir -p logs
name=$1; shift
log=logs/$name.log
[ -f /etc/rp_environment ] && { set -a; . /etc/rp_environment; set +a; }
[ -f /workspace/venv/bin/activate ] && . /workspace/venv/bin/activate
export PYTHONUNBUFFERED=1
start=$(date +%s)
{
  echo "=== START $(date '+%F %T') | name=$name | host=$(hostname) | cwd=$(pwd)"
  echo "=== CMD   $*"
  echo "=== GPU   $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)"
  "$@"
  rc=$?
  echo "=== END   $(date '+%F %T') | exit=$rc | took $(( $(date +%s) - start ))s | GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)"
  exit $rc
} 2>&1 | tee "$log"
exit ${PIPESTATUS[0]}
