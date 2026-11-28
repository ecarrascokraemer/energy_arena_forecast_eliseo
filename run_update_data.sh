#!/usr/bin/env bash
# Update the input-data store (see DATA.md). Scheduled every 3 h.
# Does NOT submit anything to the Energy Arena.
cd "$(dirname "$0")" || exit 1
LOG_DIR="$(pwd)/logs"
mkdir -p "$LOG_DIR"
LOG_PATH="$LOG_DIR/update_data_$(date +"%Y%m%d").log"
{
  echo "----- $(date '+%Y-%m-%d %H:%M:%S') -----"
  .venv/bin/python -W ignore -u update_data.py "$@"
  echo "exit code $?"
} >> "$LOG_PATH" 2>&1
# keep 30 days of logs
find "$LOG_DIR" -name 'update_data_*.log' -mtime +30 -delete 2>/dev/null
exit 0
