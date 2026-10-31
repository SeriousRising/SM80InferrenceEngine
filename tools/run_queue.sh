#!/bin/bash
# run_queue.sh NAME ITEM... : run tools/run_experiment.sh on each item (variant json or 'baseline') detached from
# the SSH session; progress in .local/queues/NAME.log, which ends with QUEUE_DONE.
set -u
cd "$(dirname "$0")/.."
NAME=$1; shift; mkdir -p .local/queues
nohup bash -c 'for v in "$@"; do echo "== $v $(date -u +%T)"; tools/run_experiment.sh "$v" 2>&1 | grep -vE "^\s*$|^\(APIServer"; done; echo QUEUE_DONE' \
  _ "$@" > ".local/queues/$NAME.log" 2>&1 < /dev/null &
echo "queue $NAME started: $*"
