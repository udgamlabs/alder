#!/bin/sh
set -eu
job=$(cd "$(dirname "$0")" && pwd)
core=$(cd "$job/../.." && pwd)
test ! -e "$job/APPROVED.json"
for item in trainer shim tiktoken; do
  mkdir -p "$job/$item"
  rsync -a --exclude='__pycache__' --exclude='.DS_Store' "$core/jobs/main-trunk/$item/" "$job/$item/"
done
mkdir -p "$job/common" "$job/rl" "$job/data"
cp "$core/posttrain/common/chat_format.py" "$job/common/chat_format.py"
for f in __init__.py rewards.py sampler.py grpo.py; do cp "$core/posttrain/rl/$f" "$job/rl/$f"; done
cp "$core/jobs/rl1/transfers.py" "$job/transfers.py"
cp "$core/posttrain/rl/tasks/out/heldout.jsonl.gz" "$job/data/rl_heldout.jsonl.gz"
cp "$core/posttrain/eval/chat_prompts.json" "$job/data/chat_prompts.json"
echo "staged aldereval3"
