#!/bin/bash
# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

# Runs the two workload shapes through vllm bench serve against a running server of serve.sh, at one, two and five
# users, greedy, and keeps every generated text in the result files.
#
#   email   five business emails, entities extracted as JSON under a schema, up to 300 generated tokens
#   rag     five questions, each on a document of about 1,800 tokens, up to 800 generated tokens
#
# Every run carries its own cache salt in its requests. Under it the server does not find the prompts of an earlier
# run in its prefix cache, and each run processes its prompts in full, as requests with new documents do.
#
# usage: bench.sh <label> <model folder> [result folder]
# label names the server, for example plain or eagle, and the model folder gives the bench its tokenizer.
# Settings of the environment: ENVIRONMENT as in serve.sh, PORT 8000 unless set, USERS "1 2 5" unless set
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LABEL=$1; MODEL=$2; RESULTS=${3:-$HERE/results}
. "${ENVIRONMENT:-/opt/vllm}/bin/activate"
PROMPTS=5; EMAIL_TOKENS=300; RAG_TOKENS=800
SALT=$(date +%s)
mkdir -p "$RESULTS"

bench() {  # bench <workload> <users> <generated tokens> [further bench arguments]
  local workload=$1 users=$2 tokens=$3; shift 3
  echo "== $LABEL, $workload, $users users"
  vllm bench serve --backend openai-chat --base-url "http://127.0.0.1:${PORT:-8000}" --endpoint /v1/chat/completions \
    --model "$MODEL" --served-model-name llama-3.1-8b --skip-chat-template \
    --dataset-name custom --dataset-path "$HERE/workloads/$workload.jsonl" \
    --num-prompts $PROMPTS --max-concurrency "$users" --custom-output-len "$tokens" --disable-shuffle --temperature 0 \
    --save-result --save-detailed --result-dir "$RESULTS" --result-filename "${LABEL}_${workload}_${users}.json" "$@"
}

body() {  # body <users> [file with the request fields of the workload]: the extra body of the requests of a run
  python - "$SALT-$1" "${2:-}" <<'PY'
import json, sys
fields = json.load(open(sys.argv[2])) if sys.argv[2] else {}
print(json.dumps(fields | {"cache_salt": sys.argv[1]}))
PY
}

for users in ${USERS:-1 2 5}; do
  bench email "$users" $EMAIL_TOKENS --extra-body "$(body "$users" "$HERE/workloads/email_schema.json")"
  bench rag "$users" $RAG_TOKENS --extra-body "$(body "$users")"
done
