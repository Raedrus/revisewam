#!/usr/bin/env bash
# Wait *outside* Isaac until there is headroom for a cold start. Retain all
# existing role-specific checks. A timeout never opens a replacement panel.
set -euo pipefail
stage=$1
case "$stage" in
    review) reserve=9200 ;;
    handoff|actor_qualify|live_review_qualify) reserve=11000 ;;
    controls) reserve=14300 ;;
    *) exit 2 ;;
esac
deadline=$(date --date='2026-12-14 15:43:54 +0800' +%s)
good=0
while (( $(date +%s) + 180 < deadline )); do
    avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
    if (( avail >= reserve )); then
        good=$((good+1))
        if (( good >= 3 )); then
            printf 'Cold start %s MiB available\n' "$avail"
            exec /bin/bash "$PWD/training/revision_v21/host_stage.sh" "$stage"
        fi
    else
        good=0
    fi
    sleep 5
done
exit 3
