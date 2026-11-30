#!/usr/bin/env bash
# Qwen3.8-27B GSQ-RCO IQ3_S (ISTA-DASLab, 11.8 GB + MTP head) vs production UD-Q4_K_XL (17.6 GB). Report only.
#  1) speed sweep: prod build vs llama.cpp master; drafters DFlash2, DSpark (2 conversions), MTP n3/n4, none
#  2) max context with the fastest config: stress.py (Anthropic /v1/messages, tools, image), PASS needs >=300 MiB min free
#  3) quality: BFCL x3 (np 2), HumanEval, multi-needle recall, ChartQA
set -u
G=~/llm-eval/gsq; R=~/llm-eval/round2; A=~/llm-eval/agentic; OUT=$G/run.tsv
PROD=~/llama.cpp-prod/build-fa/bin/llama-server; NEXT=~/llama.cpp-next/build-fa/bin/llama-server
GSQ=~/models/gsq/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf; BASE=~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf
DF=~/models/dflash/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
DSE=~/models/dspark/erlidev/Qwen3.8-27B-DSpark-Q8_0.gguf; DSA=~/models/dspark/anbeeld/Qwen3.8-27B-DSpark-Q8_0.gguf
MM=~/models/Qwen3.8-27B-mmproj-F16.gguf; TPL=~/.config/llama/qwen38-template.jinja
NTFY=${NTFY_URL:-}
export OPENAI_API_KEY=sk-local PATH=$HOME/.local/bin:$HOME/miniconda3/bin:$PATH
log() { echo "# $(date '+%F %T') $*" >> "$OUT"; }
ntfy() { curl -s -m 10 -H "Title: $1" -H "Tags: bar_chart" -d "$2" "$NTFY" >/dev/null 2>&1; }
declare -A SPEC=(
  [none]=""
  [dflash2]="-md $DF -ngld 99 --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 7"
  [dspark-e]="-md $DSE -ngld 99 --spec-type draft-dspark,ngram-mod --spec-draft-n-max 7"
  [dspark-a]="-md $DSA -ngld 99 --spec-type draft-dspark,ngram-mod --spec-draft-n-max 7"
  [dspark-e0]="-md $DSE -ngld 99 --spec-type draft-dspark --spec-draft-n-max 7"
  [mtp3]="--spec-type draft-mtp,ngram-mod --spec-draft-n-max 3"
  [mtp4]="--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4" )
SRV=; PRX=; UPCTX=
down() { kill $PRX $SRV 2>/dev/null; [ -n "$SRV" ] && wait $SRV 2>/dev/null; SRV=; PRX=; sleep 4; }
up1() { # bin model ctx np kv spec
  down
  $1 -m $2 --host 127.0.0.1 --port 8091 -ngl 99 -fa on -c $3 -np $4 -ctk q8_0 -ctv $5 ${SPEC[$6]} \
    --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --mmproj $MM --no-mmproj-offload \
    --jinja --chat-template-file $TPL --no-webui > $G/server.log 2>&1 < /dev/null & SRV=$!
  for _ in $(seq 300); do kill -0 $SRV 2>/dev/null || { log "server FAIL $(basename $(dirname $(dirname $(dirname $1)))) $6 c=$3 np=$4: $(grep -E ' E ' $G/server.log | grep -v 'normal during memory fitting' | tail -1 | cut -c1-160)"; SRV=; return 1; }
    curl -sf localhost:8091/health | grep -q ok && break; sleep 1; done
  python3 -I $A/proxy.py 8092 8091 < /dev/null & PRX=$!; sleep 1
  grep -iE 'speculative.*(fail|not init)|unsupported' $G/server.log | head -2 | while read -r l; do log "WARN $l"; done
  log "up $(basename $(dirname $(dirname $(dirname $1)))) $(basename $2) $6 c=$3 np=$4 kv=$5 vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
}
up() { # like up1, np 2: on load failure retry with ctx -16384 down to 98304
  local c=$3; while :; do up1 $1 $2 $c $4 $5 $6 && { UPCTX=$c; return 0; }
    c=$((c - 16384)); [ $4 -gt 1 ] && [ $c -ge 98304 ] || return 1; done; }
bfcl() { # job-name
  [ -e $A/jobs/bfcl/$1/DONE ] && return
  local slot=$(( UPCTX / 2 )); [ $slot -gt 65536 ] && slot=65536; local out=$(( slot / 4 )); [ $out -gt 16384 ] && out=16384
  local mi="{\"max_input_tokens\":$slot,\"max_output_tokens\":$out,\"input_cost_per_token\":0,\"output_cost_per_token\":0}"
  harbor run -d bfcl_parity@1.0 -a terminus-2 -m openai/local --ak api_base=http://127.0.0.1:8092/v1 --ak temperature=0.6 \
    --ak record_terminal_session=false --ak "model_info=$mi" --agent-timeout-multiplier 2 -n 2 \
    -o $A/jobs/bfcl --job-name $1 -y -q > $A/jobs/bfcl/$1.log 2>&1 < /dev/null
  log "bfcl $1 rc=$? slot=$slot $(grep -oE 'Mean: [0-9.]+' $A/jobs/bfcl/$1.log | tail -1)"; touch $A/jobs/bfcl/$1/DONE
}
meantg() { awk -F'\t' -v l="$1" '$1==l { for (i=1;i<=NF;i++) if ($i ~ /^tg=/) { s+=substr($i,4); n++ } } END { if (n) printf "%.1f", s/n; else print 0 }' $OUT; }

for f in $GSQ $DF $DSE; do [ -e $f ] || { log "SKIP: missing $f"; ntfy "GSQ test skipped" "Missing $(basename $f)"; exit 0; }; done
: > $R/ACTIVE_UNIT
for u in llama-hq llama-qwen llama-qwen-heretic; do systemctl --user is-active -q $u && echo $u > $R/ACTIVE_UNIT; done
[ -s $R/ACTIVE_UNIT ] || { log "SKIP: no LLM unit active"; ntfy "GSQ test skipped" "GPU busy (game mode?)."; exit 0; }
log "start (was $(cat $R/ACTIVE_UNIT)) prod=$(git -C ~/llama.cpp-prod log -1 --format=%h) next=$(git -C ~/llama.cpp-next log -1 --format=%h)"
ntfy "GSQ IQ3_S test started" "Speed, max context, BFCL x3, HumanEval. :8080 down."
( while sleep 60; do find $A/jobs -type f -size +1G \( -name '*.pane' -o -name '*.cast' -o -name '*.txt' \) -exec truncate -s 0 {} \; ; done ) &
systemctl --user stop llama-hq llama-qwen llama-qwen-heretic; sleep 5

PREV=$(grep -oP "^# \S+ \S+ BEST \K\S+ \S+" $OUT | tail -1)
if [ -n "$PREV" ]; then read -r BB BS <<< "$PREV"; BIN=$PROD; [ $BB = next ] && BIN=$NEXT; log "resume: speed sweep already done, BEST $BB $BS"; else
# --- 1) speed sweep, ctx 131072 np 1, thinking on (sbench) + thinking off (1 stream) ---
BEST=; BESTTG=0
for b in prod next; do
  BIN=$PROD; [ $b = next ] && BIN=$NEXT; [ -x $BIN ] || { log "SKIP build $b (missing)"; continue; }
  for s in none dflash2 dspark-e dspark-e0 dspark-a mtp3 mtp4; do
    [ $b = next ] && [ $s = none ] && continue
    [ $s = dspark-a ] && [ ! -e $DSA ] && continue
    up1 $BIN $GSQ 131072 1 q4_0 $s || continue
    l=gsq-$b-$s
    python3 -I ~/llm-eval/hyperink/sbench.py 8091 $l 0,32000,100000 >> $OUT 2>&1
    python3 -I $R/conc.py 8091 $l-nothink 1 0 >> $OUT 2>&1
    grep -oE 'draft acceptance rate = [0-9.]+|accept[a-z_ ]*= *[0-9.]+' $G/server.log | tail -1 | sed "s/^/# $l /" >> $OUT
    t=$(meantg $l); log "speed $l mean_tg=$t"
    if awk -v a=$t -v b=$BESTTG 'BEGIN{exit !(a>b)}'; then BEST="$b $s"; BESTTG=$t; fi
  done
done
# reference: production model on master build with DFlash2 (separates build effect from quant effect)
[ -x $NEXT ] && up1 $NEXT $BASE 131072 1 q4_0 dflash2 && { python3 -I ~/llm-eval/hyperink/sbench.py 8091 udq4-next-dflash2 0,32000,100000 >> $OUT 2>&1; log "speed udq4-next-dflash2 mean_tg=$(meantg udq4-next-dflash2)"; }
[ -n "$BEST" ] || { log "no config came up"; down; exit 1; }
read -r BB BS <<< "$BEST"; BIN=$PROD; [ $BB = next ] && BIN=$NEXT
log "BEST $BB $BS mean_tg=$BESTTG"; ntfy "GSQ: speed" "$(grep -E '^# .* speed ' $OUT | cut -c23-)"

fi
PCTX=$(grep -oP "^# \S+ \S+ CTX CHOSEN \K[0-9]+" $OUT | tail -1)
if [ -n "$PCTX" ]; then CTX=$PCTX; log "resume: ctx already chosen $CTX"; else
# --- 2) max context with best config (K q8_0 V q4_0, np 1) ---
CTX=
for c in 262144 229376 196608 163840 147456; do
  up1 $BIN $GSQ $c 1 q4_0 $BS || continue
  UNIT=pid:$SRV STRESS_URL=http://127.0.0.1:8091/v1/messages timeout 3h python3 -I ~/llm-eval/stress.py $c > $G/stress-$c.log 2>&1; rc=$?
  mf=$(grep -oP '^PASS.*minfree=\K[0-9]+' $G/stress-$c.log | tail -1)
  log "stress ctx=$c rc=$rc minfree=${mf:-?} $(grep -E '^(PASS|FAIL)' $G/stress-$c.log | tail -1 | cut -c1-150)"
  log "$(grep -E '^(vision|tool) answer' $G/stress-$c.log | tr '\n' ' ' | cut -c1-200)"
  if [ $rc = 0 ] && [ "${mf:-0}" -ge 300 ]; then CTX=$c; break; fi
done
[ -n "$CTX" ] || CTX=131072
log "CTX CHOSEN $CTX"; ntfy "GSQ: max context" "$CTX ($BB $BS)"

fi
# --- 3) quality ---
if up $BIN $GSQ $CTX 2 q4_0 $BS; then
  log "np2 ctx=$UPCTX"
  python3 -I $R/conc.py 8091 gsq-np2 1,2 0 >> $OUT 2>&1
  python3 -I $R/conc.py 8091 gsq-np2 1,2 30000 >> $OUT 2>&1
  bfcl gsq-iq3s-1; bfcl gsq-iq3s-2; bfcl gsq-iq3s-3
  EVAL_EXTERNAL_PORT=8091 EVAL_PARALLEL=2 python3 -I ~/llm-eval/eval.py gsq-iq3s $GSQ > $G/eval.log 2>&1
  log "humaneval rc=$? $(grep -iE 'humaneval|pass' $G/eval.log | tail -1 | cut -c1-150)"
fi
if up1 $BIN $GSQ $CTX 1 q4_0 $BS; then
  d="16000,32000,64000,100000"; [ $CTX -gt 160000 ] && d="$d,150000"; d="$d,$((CTX - 8000))"
  python3 -I $R/niah.py 8091 gsq $d 3 >> $OUT 2>&1
  $R/.venv/bin/python -I $R/vision.py 8091 gsq $R/data/chartqa-test.parquet 200 > $G/vision.jsonl 2>&1
  log "$(tail -1 $G/vision.jsonl | cut -c3-)"
fi
down
log "DONE"
ntfy "GSQ IQ3_S test finished" "$(grep -E '^# .*(BEST|CTX CHOSEN|bfcl|humaneval|relaxed|stress ctx)' $OUT | cut -c23- | cut -c1-150)
$(grep -E '^# gsq depth' $OUT)"
