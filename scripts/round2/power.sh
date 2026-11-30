#!/usr/bin/env bash
# Power-limit sweep on the server at :8091 (already running). Needs: sudo -n /usr/bin/nvidia-smi -pl <W>
# Usage: power.sh <out.tsv>
OUT=$1; R=~/llm-eval/round2
sudo -n /usr/bin/nvidia-smi -pl 350 >/dev/null 2>&1 || { echo "# power: sudo not allowed, skipped" >> $OUT; exit 0; }
for pl in 350 300 280 250 220 200; do
  sudo -n /usr/bin/nvidia-smi -pl $pl >/dev/null
  ( while :; do nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits >> $R/pw-$pl.csv; sleep 0.5; done ) & P=$!
  python3 -I $R/conc.py 8091 pl$pl 1 0 > $R/pw-$pl.txt 2>&1
  python3 -I $R/conc.py 8091 pl$pl 1 30000 >> $R/pw-$pl.txt 2>&1
  kill $P
  W=$(awk -F', ' '$1>120{s+=$1;t=($2>t?$2:t);n++} END{printf "%.0f W avg, max %d C", s/n, t}' $R/pw-$pl.csv)
  echo "power pl=$pl $(grep -oE 'depth~[0-9]+\saggregate_tg=[0-9.]+' $R/pw-$pl.txt | tr '\n\t' '  ') | $W" >> $OUT
  rm -f $R/pw-$pl.csv
done
sudo -n /usr/bin/nvidia-smi -pl 350 >/dev/null
