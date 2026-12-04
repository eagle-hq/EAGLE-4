#!/bin/bash
# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

# Measures on this machine how many draft tokens the EAGLE-4 server verifies at each number of running requests.
#
# How many drafts pay depends on the machine. A step that verifies more tokens takes longer, by an amount that the
# memory bandwidth and the cores of the machine set, and a draft pays only while the tokens it adds outweigh that
# time. For each draft count the script starts the server of serve.sh with that count at every load, sends the
# workloads at each number of users and times the decode rounds into calibration/. At the next start of serve.sh the
# harness takes from that folder, for each load, the count with the most tokens per second.
#
# usage: calibrate.sh <model folder> <head folder> [vllm serve arguments]
# Settings of the environment: those of serve.sh, and
#   DRAFTS      the draft counts to time, "0 1 2 3 5" unless set. 0 is the round without drafts and is required
#   USERS       the numbers of running requests to time, "1 2 3 5 8" unless set
#   WORKLOADS   the prompt files of workloads/ to send, "email rag" unless set
#   TOKENS      the generated tokens of a request, 300 unless set
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL=$1; HEAD=$2; shift 2
FOLDER=$HERE/calibration
. "${ENVIRONMENT:-/opt/vllm}/bin/activate"
# A server that already answers on the port would be timed in place of the servers of this script.
if curl -sf -o /dev/null "http://127.0.0.1:${PORT:-8000}/health"; then
  echo "a server already runs on port ${PORT:-8000}, stop it before the calibration"; exit 1
fi
rm -rf "$FOLDER"; mkdir "$FOLDER"

for drafts in ${DRAFTS:-0 1 2 3 5}; do
  DRAFTS_BY_REQUESTS="[[1, 1024, $drafts]]" "$HERE/serve.sh" eagle "$MODEL" "$HEAD" "$@" \
    > "$FOLDER/serve_$drafts.log" 2>&1 &
  server=$!
  until curl -sf -o /dev/null "http://127.0.0.1:${PORT:-8000}/health"; do
    kill -0 $server 2>/dev/null || { echo "the server did not start, see $FOLDER/serve_$drafts.log"; exit 1; }
    sleep 5
  done
  python "$HERE/calibrate.py" measure "$FOLDER" "$drafts" ${USERS:-1 2 3 5 8}
  kill $server; wait $server 2>/dev/null || true
done
python "$HERE/calibrate.py" schedule "$FOLDER"
