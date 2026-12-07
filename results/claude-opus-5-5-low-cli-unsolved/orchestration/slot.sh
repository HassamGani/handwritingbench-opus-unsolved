#!/bin/bash
# one worker slot: claims groups from the queue until none are left
S=orchestration
cd .
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
n=$(wc -l < $S/groups.txt)
for ((i=0;i<n;i++)); do
  NN=$(printf %02d $i)
  mkdir $S/claims/w$NN 2>/dev/null || continue
  echo $$ > $S/claims/w$NN/pid
  AL=$(sed -n "$((i+1))p" $S/groups.txt)
  uv run hwbench run claude_cli --model claude-opus-5-5 --effort low --tasks subsets/unsolved-v0.4.2.jsonl \
    --alphabet "$AL" --trials 1 --out runs/claude-opus-5-5-low-cli-unsolved/w$NN \
    >> runs/claude-opus-5-5-low-cli-unsolved/logs/w$NN.log 2>&1
  echo $? > $S/claims/w$NN/exit
done
