#!/bin/bash
# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

# Starts one vLLM server for Llama 3.1 8B Instruct on the CPU, with plain decoding or with EAGLE-4.
#
# Both modes run the same engine build, the same weights and the same dtype, which is the engine's default on Power,
# bfloat16. The EAGLE-4 mode adds the draft head and verifies a chain of draft tokens in each step. The number of
# drafts follows the number of running requests, by the table that calibrate.sh measures on this machine, and
# without a calibration by five drafts for one request, two for two or three requests and one for four and more.
#
# usage: serve.sh plain <model folder> [vllm serve arguments]
#        serve.sh eagle <model folder> <head folder> [vllm serve arguments]
# Settings of the environment, each with the engine's meaning:
#   ENVIRONMENT                 the folder install.sh installed into, /opt/vllm unless set
#   VLLM_CPU_OMP_THREADS_BIND   the logical CPUs of the model threads. Unset, the engine chooses them itself among the
#                               CPUs the process may use, by its rule for Power in vllm/utils/ompmultiprocessing.py
#   VLLM_CPU_KVCACHE_SPACE      GiB of key value cache, 24 unless set
#   PORT, CONTEXT               8000 and 32768 unless set
#   DRAFTS_BY_REQUESTS          the draft table of the EAGLE-4 mode, which replaces the calibrated one
#   LD_PRELOAD                  the libraries loaded first. Unset, tcmalloc where it is installed
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=$1; MODEL=$2; shift 2
. "${ENVIRONMENT:-/opt/vllm}/bin/activate"
export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-24}
# The engine's image for Power preloads tcmalloc (docker/Dockerfile.ppc64le of the engine), and the engine asks for
# it at each start. install.sh installs it where the repositories of the machine hold it.
TCMALLOC=/usr/lib64/libtcmalloc.so.4
if [ -z "${LD_PRELOAD:-}" ] && [ -e $TCMALLOC ]; then export LD_PRELOAD=$TCMALLOC; fi
# The number of drafts follows the number of running requests. calibrate.sh times the rounds of this machine into
# calibration/, and the harness takes from them the draft count with the most tokens per second at each load. Without
# a calibration the counts come from a table, as [first size, last size, drafts], whose last count holds for every
# larger number of requests. DRAFTS_BY_REQUESTS replaces that table, which is how calibrate.sh times one count.
CALIBRATED='{"method": "eagle_harness", "model": "%s", "disable_eagle_block_drop": true,
  "method_config": {"mode": "serve", "intensity": "chain_intensity", "data_path": "%s"}}'
TABLE='{"method": "eagle_harness", "model": "%s", "disable_eagle_block_drop": true,
  "num_speculative_tokens": 5, "num_speculative_tokens_per_batch_size": %s,
  "method_config": {"mode": "static", "node_top_k": 1, "tree_depth": 5, "max_verify_width": 6}}'
case $MODE in
  plain) SPECULATIVE=() ;;
  eagle)
    HEAD=$1; shift
    if [ -z "${DRAFTS_BY_REQUESTS:-}" ] && [ -f "$HERE/calibration/rounds/chain.json" ]; then
      printf -v CONFIG "$CALIBRATED" "$HEAD" "$HERE/calibration"
    else
      printf -v CONFIG "$TABLE" "$HEAD" "${DRAFTS_BY_REQUESTS:-[[1, 1, 5], [2, 3, 2], [4, 8, 1]]}"
    fi
    SPECULATIVE=(--speculative-config "$CONFIG") ;;
  *) echo "the mode is plain or eagle"; exit 1 ;;
esac
exec vllm serve "$MODEL" --served-model-name llama-3.1-8b --max-model-len "${CONTEXT:-32768}" \
  --host 127.0.0.1 --port "${PORT:-8000}" "${SPECULATIVE[@]}" "$@"
