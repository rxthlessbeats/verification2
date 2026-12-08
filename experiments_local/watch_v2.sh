#!/bin/zsh
# Live progress of the prompt-v2 AppWorld train verifier rerun. Ctrl+C to exit.
D=${1:-outputs/prompt-v2-aw-train}
TOTAL=588
cd "${0:A:h}/.." || exit 1
while true; do
  clear
  done_n=$(ls "$D"/api_cache/*.json 2>/dev/null | wc -l | tr -d ' ')
  active=$(ls "$D"/api_cache/*.lock 2>/dev/null | wc -l | tr -d ' ')
  pct=$((done_n * 100 / TOTAL))
  bar=$(printf '%*s' $((pct / 2)) '' | tr ' ' '#')
  echo "prompt-v2 · AppWorld train · 147 tasks x 4 views"
  echo
  printf "[%-50s] %3d%%  %d / %d  (in flight: %d)\n" "$bar" "$pct" "$done_n" "$TOTAL" "$active"
  echo
  if [[ -n $(ls -d "$D"/analysis-* 2>/dev/null) ]]; then
    echo "DONE - results in $D/analysis-*"
  elif pgrep -f run_v2.py >/dev/null; then
    echo "running... $(date +%H:%M:%S)"
  else
    echo "process not running - see experiments_local/run_v2.log:"
    tail -5 experiments_local/run_v2.log
  fi
  sleep 5
done
