#!/bin/bash
R=./runs/claude-opus-5-5-low-cli-unsolved
S=orchestration
now=$(date +%s)
echo "done: $(find $R -name actions.json | wc -l)/3084  elapsed: $(( (now-$(cat $S/start_epoch))/60 ))m  load: $(cut -d' ' -f1 /proc/loadavg)  memavail: $(free -m | awk '/Mem/{print $7}')MB  workers: $(pgrep -af 'hwbench run claude_cli' | grep -c '\.venv/bin/python')"
for c in $S/claims/w*; do w=$(basename $c); l=$R/logs/$w.log
  st=$([ -f $c/exit ] && echo "exit=$(cat $c/exit)" || echo running)
  age=$(( now - $(stat -c %Y $l 2>/dev/null || echo $now) ))
  echo "$w $st trials=$(grep -c 'trial ' $l 2>/dev/null) idle=${age}s limits=$(grep -c 'usage limit' $l 2>/dev/null) tb=$(grep -c Traceback $l 2>/dev/null)"
done | awk '{if ($2!="exit=0" || $5!="limits=0" || $6!="tb=0" || $4+0>1200) print; else ok++} END{print ok+0, "groups finished cleanly"}' FS=' ' OFS=' '
