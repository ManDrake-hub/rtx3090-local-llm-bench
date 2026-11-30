#!/usr/bin/env bash
# NInfer-all (iamwavecut/ninfer-all, Docker image) serving Qwen3.8-27B GSQ-RCO IQ3_S (WaveCut NInfer-v3 artifact). Report only.
#  1) speed: MTP 3 vs DFlash2 5 (thinking on sbench + thinking off), vision on
#  2) max context with the faster drafter (rk8v4 KV), agentic stress over /v1/messages (>=300 MiB min free)
#  3) BFCL x2 (2 concurrent), multi-needle recall, ChartQA
# Container: internal network (no Internet), no published ports, caps dropped, RAM capped, model mounted read-only.
set -u
N=~/llm-eval/ninfer; R=~/llm-eval/round2; H=$R/hq; A=~/llm-eval/agentic; OUT=$N/run.tsv
IMG=ghcr.io/iamwavecut/ninfer-all:latest
ART=/models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
NTFY=${NTFY_URL:-}
export OPENAI_API_KEY=sk-local PATH=$HOME/.local/bin:$HOME/miniconda3/bin:$PATH
log() { echo "# $(date '+%F %T') $*" >> "$OUT"; }
ntfy() { curl -s -m 10 -H "Title: $1" -H "Tags: bar_chart" -d "$2" "$NTFY" >/dev/null 2>&1; }
APIDS=; ML=0
stop_ni() { kill $APIDS 2>/dev/null; APIDS=; docker rm -f ninfer >/dev/null 2>&1; sleep 3; }
start_ni() { # label ctx kv spec drafts conc
  local l=$1 c=$2 kv=$3 sp=$4 dt=$5 mc=$6; stop_ni
  docker run -d --name ninfer --gpus all --network hq-net --cap-drop ALL --security-opt no-new-privileges \
    --memory 26g --shm-size 8g --pids-limit 8192 --ulimit memlock=-1 \
    -v $HOME/models/ninfer/gsq-iq3s:/models:ro -v ninfer-cache:/cache $IMG serve $ART \
    --host 0.0.0.0 --port 8080 --model-id qwen3.8-27b --max-context $c --kv-capacity $((c * mc)) --kv-dtype $kv --gdn-state-fp16 \
    --spec $sp --draft-tokens $dt --max-concurrency $mc --vision > /dev/null 2>> $OUT || { log "$l docker run FAIL"; return 1; }
  IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' ninfer)
  local ok=0; for _ in $(seq 180); do curl -sf -m 3 http://$IP:8080/v1/models >/dev/null && { ok=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' ninfer 2>/dev/null)" = true ] || break; sleep 5; done
  if [ $ok = 0 ]; then docker logs --tail 60 ninfer > $N/fail-$l.log 2>&1; log "$l FAIL boot: $(grep -iE 'error|fail|memory' $N/fail-$l.log | tail -1 | cut -c1-200)"; return 1; fi
  ML=$c
  python3 -I $H/adapter.py 8091 $IP:8080 --model=qwen3.8-27b < /dev/null & APIDS="$APIDS $!"
  python3 -I $H/adapter.py 8092 $IP:8080 --fill --model=qwen3.8-27b < /dev/null & APIDS="$APIDS $!"
  sleep 2; log "$l up ctx=$c kv=$kv spec=$sp/$dt conc=$mc vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
}
meantg() { awk -F'\t' -v l="$1" '$1==l { for (i=1;i<=NF;i++) if ($i ~ /^tg=/) { s+=substr($i,4); n++ } } END { if (n) printf "%.1f", s/n; else print 0 }' $OUT | tr , .; }
bfcl() { # job-name
  [ -e $A/jobs/bfcl/$1/DONE ] && return
  local mi='{"max_input_tokens":65536,"max_output_tokens":16384,"input_cost_per_token":0,"output_cost_per_token":0}'
  harbor run -d bfcl_parity@1.0 -a terminus-2 -m openai/local --ak api_base=http://127.0.0.1:8092/v1 --ak temperature=0.6 \
    --ak record_terminal_session=false --ak "model_info=$mi" --agent-timeout-multiplier 2 -n 2 \
    -o $A/jobs/bfcl --job-name $1 -y -q > $A/jobs/bfcl/$1.log 2>&1 < /dev/null
  log "bfcl $1 rc=$? $(grep -oE 'Mean: [0-9.]+' $A/jobs/bfcl/$1.log | tail -1)"; touch $A/jobs/bfcl/$1/DONE
}

[ -e $HOME/models/ninfer/gsq-iq3s/$(basename $ART) ] || { log "SKIP: artifact missing"; ntfy "NInfer test skipped" "Artifact missing."; exit 0; }
: > $R/ACTIVE_UNIT
for u in llama-hq llama-qwen llama-qwen-heretic; do systemctl --user is-active -q $u && echo $u > $R/ACTIVE_UNIT; done
[ -s $R/ACTIVE_UNIT ] || { log "SKIP: no LLM unit active"; ntfy "NInfer test skipped" "GPU busy or server off."; exit 0; }
log "start (was $(cat $R/ACTIVE_UNIT)) image=$(docker image inspect -f '{{index .RepoDigests 0}}' $IMG | cut -c1-90)"
ntfy "NInfer test started" "GSQ IQ3_S on NInfer: speed, context, BFCL. :8080 down."
( while sleep 60; do find $A/jobs -type f -size +1G \( -name '*.pane' -o -name '*.cast' -o -name '*.txt' \) -exec truncate -s 0 {} \; ; done ) &
systemctl --user stop llama-hq llama-qwen llama-qwen-heretic; sleep 5
docker network create --internal hq-net >/dev/null 2>&1

# 1) speed
BEST=; BT=0
PREV=$(grep -oP "^# .* BEST \K\S+ \S+" $OUT | tail -1)
[ -n "$PREV" ] && { BEST=$PREV; BT=$(grep -oP "^# .* BEST .* mean_tg=\K\S+" $OUT | tail -1); log "speed skipped, reuse BEST $BEST"; }
[ -n "$PREV" ] || for cfg in "mtp 3" "dflash2 5"; do
  read -r sp dt <<< "$cfg"; l=ni-$sp$dt
  start_ni $l 131072 rk8v4 $sp $dt 1 || continue
  python3 -I ~/llm-eval/hyperink/sbench.py 8091 $l 0,32000,100000 >> $OUT 2>&1
  python3 -I $R/conc.py 8091 $l-nothink 1 0 >> $OUT 2>&1
  python3 -I $R/conc.py 8091 $l-nothink 1 30000 >> $OUT 2>&1
  t=$(meantg $l); log "speed $l mean_tg=$t"
  awk -v a=$t -v b=$BT 'BEGIN{exit !(a>b)}' && { BEST="$sp $dt"; BT=$t; }
done
[ -n "$BEST" ] || { log "no config came up"; stop_ni; exit 1; }
read -r SP DT <<< "$BEST"; log "BEST $SP $DT mean_tg=$BT"

# 2) max context + agentic stress (Anthropic /v1/messages, tools, image)
CTX=
for c in 262144 196608 147456; do
  start_ni ni-ctx$c $c rk8v4 $SP $DT 1 || continue
  UNIT=docker:ninfer STRESS_URL=http://127.0.0.1:8091/v1/messages timeout 1h python3 -I ~/llm-eval/stress.py $c > $N/stress-$c.log 2>&1; rc=$?
  mf=$(grep -oP '^PASS.*minfree=\K[0-9]+' $N/stress-$c.log | tail -1)
  log "stress ctx=$c rc=$rc minfree=${mf:-?} $(grep -E '^(PASS|FAIL)' $N/stress-$c.log | tail -1 | cut -c1-150)"
  log "$(grep -E '^(vision|tool) answer' $N/stress-$c.log | tr '\n' ' ' | cut -c1-200)"
  if [ $rc = 0 ] && [ "${mf:-0}" -ge 300 ]; then CTX=$c; break; fi
done
[ -n "$CTX" ] || CTX=131072
log "CTX CHOSEN $CTX"; ntfy "NInfer: context" "$CTX ($SP $DT), mean speed $BT"

# 3) quality: 2 concurrent requests for BFCL, then recall + vision
if start_ni ni-bfcl $CTX rk8v4 $SP $DT 2 || start_ni ni-bfcl1 $CTX rk8v4 $SP $DT 1; then
  python3 -I $R/conc.py 8091 ni-np2 1,2 0 >> $OUT 2>&1
  python3 -I $R/conc.py 8091 ni-np2 1,2 30000 >> $OUT 2>&1
  bfcl ninfer-gsq-1
  d="16000,32000,64000,100000"; [ $CTX -gt 160000 ] && d="$d,150000"; d="$d,$((CTX - 8000))"
  python3 -I $R/niah.py 8091 ninfer $d 2 >> $OUT 2>&1
  $R/.venv/bin/python -I $R/vision.py 8091 ninfer $R/data/chartqa-test.parquet 200 > $N/vision.jsonl 2>&1
  log "$(tail -1 $N/vision.jsonl | cut -c3-)"
fi
docker logs ninfer > $N/container-last.log 2>&1
stop_ni
log "DONE"
ntfy "NInfer test finished" "$(grep -E '^# .*(speed|BEST|CTX CHOSEN|stress ctx|bfcl|relaxed)' $OUT | cut -c23- | cut -c1-150)
$(grep -E '^# ninfer depth' $OUT)"
