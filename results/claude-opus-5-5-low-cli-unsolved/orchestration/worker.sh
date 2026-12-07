#!/bin/bash
# usage: worker.sh NN  (NN = 00..03)
cd .
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
i=$((10#$1)); AL=$(sed -n "$((i+1))p" orchestration/groups.txt)
exec uv run hwbench run claude_cli --model claude-opus-5-5 --effort low --tasks subsets/unsolved-v0.4.2.jsonl \
  --alphabet "$AL" --trials 1 --out runs/claude-opus-5-5-low-cli-unsolved/w$1 \
  >> runs/claude-opus-5-5-low-cli-unsolved/logs/w$1.log 2>&1
