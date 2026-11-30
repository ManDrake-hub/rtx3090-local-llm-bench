#!/usr/bin/env bash
# Round 2: validate the production configs. Usage: run.sh 1|2
#  stage 1: heretic stress (fix ctx), concurrency, BFCL base+heretic (prod config), long-context recall, ChartQA vision
#  stage 2: BFCL repeats (base prod x2, heretic x2, base q8 KV x2), Terminal-Bench 2 subset (14 tasks) base+heretic
# Report only, except: heretic ctx is lowered to the largest stress-passing value (backup .bak-preround2).
set -u
STAGE=$1
R=~/llm-eval/round2; A=~/llm-eval/agentic; OUT=$R/stage$STAGE.tsv
BIN=~/llama.cpp-prod/build-fa/bin/llama-server
BASE=~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf
HER=~/models/Qwen3.8-27B-Heretic-RVN-Q4_K_M-multilingual-mtp.gguf
DR=~/models/dflash/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
MM=~/models/Qwen3.8-27B-mmproj-F16.gguf
TPL=~/.config/llama/qwen38-template.jinja
HU=~/.config/systemd/user/llama-qwen-heretic.service
NTFY=${NTFY_URL:-}
export OPENAI_API_KEY=sk-local PATH=$HOME/.local/bin:$HOME/miniconda3/bin:$PATH
log() { echo "# $(date '+%F %T') $*" >> "$OUT"; }
ntfy() { curl -s -H "Title: $1" -H "Tags: bar_chart" -d "$2" "$NTFY" >/dev/null 2>&1; }
SRV=; PRX=
down() { kill $PRX $SRV 2>/dev/null; [ -n "$SRV" ] && wait $SRV 2>/dev/null; SRV=; PRX=; sleep 4; }
UPCTX=
up() { # model ctx np kv ; on load failure retry with ctx -16384 (min 98304 when np 2)
  local c=$2
  while :; do up1 $1 $c $3 $4 && { UPCTX=$c; return 0; }
    c=$((c - 16384)); [ $3 -gt 1 ] && [ $c -ge 98304 ] || return 1; done
}
up1() {
  down
  $BIN -m $1 --host 127.0.0.1 --port 8091 -ngl 99 -fa on -c $2 -np $3 -ctk q8_0 -ctv $4 \
    -md $DR -ngld 99 --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 7 \
    --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --mmproj $MM --no-mmproj-offload \
    --jinja --chat-template-file $TPL --no-webui > $R/server.log 2>&1 < /dev/null & SRV=$!
  for _ in $(seq 300); do kill -0 $SRV 2>/dev/null || { log "server FAIL $(basename $1) c=$2 np=$3 kv=$4: $(grep -E ' E ' $R/server.log | tail -1 | cut -c1-200)"; SRV=; return 1; }
    curl -sf localhost:8091/health | grep -q ok && break; sleep 1; done
  python3 -I $A/proxy.py 8092 8091 < /dev/null & PRX=$!; sleep 1
  log "up $(basename $1) c=$2 np=$3 kv=$4 vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
}
bfcl() { # job-name np slot_ctx
  local name=$1 np=$2 slot=$3; [ -n "$UPCTX" ] && [ $(( UPCTX / np )) -lt $slot ] && slot=$(( UPCTX / np )); local out=$(( slot / 4 )); [ $out -gt 16384 ] && out=16384
  [ -e $A/jobs/bfcl/$name/DONE ] && return
  local mi="{\"max_input_tokens\":$slot,\"max_output_tokens\":$out,\"input_cost_per_token\":0,\"output_cost_per_token\":0}"
  harbor run -d bfcl_parity@1.0 -a terminus-2 -m openai/local --ak api_base=http://127.0.0.1:8092/v1 --ak temperature=0.6 \
    --ak record_terminal_session=false --ak "model_info=$mi" --agent-timeout-multiplier 2 -n $np \
    -o $A/jobs/bfcl --job-name $name -y -q > $A/jobs/bfcl/$name.log 2>&1 < /dev/null
  log "bfcl $name rc=$? $(grep -oE 'Mean: [0-9.]+' $A/jobs/bfcl/$name.log | tail -1)"; touch $A/jobs/bfcl/$name/DONE
}
TB=(break-filter-js-from-html gpt2-codegolf largest-eigenval llm-inference-batching-scheduler merge-diff-arc-agi-task
    modernize-scientific-stack password-recovery path-tracing-reverse portfolio-optimization pytorch-model-cli regex-chess
    reshard-c4-data winning-avg-corewars write-compressor)
tbench() { # job-name
  local name=$1 inc=(); for t in "${TB[@]}"; do inc+=(-i "$t"); done
  [ -e $A/jobs/tbench2/$name/DONE ] && return
  local sl=65536; [ -n "$UPCTX" ] && [ $(( UPCTX / 2 )) -lt $sl ] && sl=$(( UPCTX / 2 )); local mi='{"max_input_tokens":'$sl',"max_output_tokens":16384,"input_cost_per_token":0,"output_cost_per_token":0}'
  mkdir -p $A/jobs/tbench2
  harbor run -d terminal-bench@2.0 "${inc[@]}" -a terminus-2 -m openai/local --ak api_base=http://127.0.0.1:8092/v1 --ak temperature=0.6 \
    --ak record_terminal_session=false --ak "model_info=$mi" --agent-timeout-multiplier 2 -n 2 \
    -o $A/jobs/tbench2 --job-name $name -y -q > $A/jobs/tbench2/$name.log 2>&1 < /dev/null
  log "tbench2 $name rc=$? $(grep -oE 'Mean: [0-9.]+' $A/jobs/tbench2/$name.log | tail -1)"; touch $A/jobs/tbench2/$name/DONE
}

while systemctl --user is-active -q qwen4-bench; do sleep 60; done
# --- take the GPU only if an LLM unit is running (not in game mode) ---
: > $R/ACTIVE_UNIT
for u in llama-hq llama-qwen llama-qwen-heretic; do systemctl --user is-active -q $u && echo $u > $R/ACTIVE_UNIT; done
[ -s $R/ACTIVE_UNIT ] || { log "SKIP: no LLM unit active (game mode?)"; ntfy "Round2 stage $STAGE skipped" "GPU busy (game mode?). Restart by hand."; exit 0; }
log "stage $STAGE start (was $(cat $R/ACTIVE_UNIT))"
ntfy "Round2 stage $STAGE started" "Server :8080 down during tests, restarts by itself at the end."
( while sleep 60; do find $A/jobs -type f -size +1G \( -name '*.pane' -o -name '*.cast' -o -name '*.txt' \) -exec truncate -s 0 {} \; ; done ) &
systemctl --user stop llama-hq llama-qwen llama-qwen-heretic; sleep 5

if [ "$STAGE" = 1 ]; then
  # 1) heretic stress on the real unit, step ctx down until PASS with >=300 MiB min free
  cp -n $HU $HU.bak-preround2
  if [ -e $R/HERETIC_OK ]; then HCTX=$(grep -oP -- '-c \K[0-9]+(?= -np 1)' $HU); log "heretic stress already done, HCTX=$HCTX"; else
  for ctx in 172032 163840 155648 147456; do
    sed -i -E "s/-c [0-9]+ -np 1/-c $ctx -np 1/" $HU; systemctl --user daemon-reload; systemctl --user start llama-qwen-heretic
    for _ in $(seq 120); do curl -sf localhost:8080/health | grep -q ok && break; sleep 2; done
    UNIT=llama-qwen-heretic timeout 3h python3 -I ~/llm-eval/stress.py $ctx > $R/stress-heretic-$ctx.log 2>&1; rc=$?
    mf=$(grep -oP '^PASS.*minfree=\K[0-9]+' $R/stress-heretic-$ctx.log | tail -1)
    systemctl --user stop llama-qwen-heretic; sleep 5
    log "heretic stress ctx=$ctx rc=$rc minfree=${mf:-?} $(tail -1 $R/stress-heretic-$ctx.log | cut -c1-150)"
    if [ $rc = 0 ] && [ "${mf:-0}" -ge 300 ]; then HCTX=$ctx; break; fi
  done
  if [ -n "${HCTX:-}" ]; then
    log "heretic CHOSEN $HCTX"; touch $R/HERETIC_OK
    sed -i "s/abliterated Q4_K_M + DFlash2 · [0-9]*k ctx · :8080\",/abliterated Q4_K_M + DFlash2 · $((HCTX \/ 1024))k ctx · :8080\",/" ~/gamectl/config.json
    grep -q "abliterated Q4_K_M + DFlash2 · $((HCTX / 1024))k" ~/gamectl/config.json && systemctl --user restart gamectl
  else HCTX=147456; log "heretic: no ctx passed, unit left at 147456"; touch $R/HERETIC_OK; fi
  fi
  ntfy "Round2: heretic stress" "Heretic context: $HCTX"

  # 2) base: concurrency (np 2) then BFCL prod config
  if up $BASE 131072 2 q4_0; then
    $R/power.sh $OUT
    python3 -I $R/conc.py 8091 base-np2 1,2 0 >> $OUT 2>&1
    python3 -I $R/conc.py 8091 base-np2 1,2 30000 >> $OUT 2>&1
    bfcl r2-base-prod-1 2 65536
  fi
  # 3) heretic BFCL prod config
  up $HER 131072 2 q4_0 && bfcl r2-heretic-prod-1 2 65536
  ntfy "Round2: BFCL" "$(grep -E 'bfcl r2' $OUT | cut -c23-)"
  # 4) long-context recall + vision, np 1 at production ctx
  for m in base:$BASE:147456 heretic:$HER:$HCTX; do
    IFS=: read -r name gg ctx <<< "$m"
    up $gg $ctx 1 q4_0 || continue
    python3 -I $R/niah.py 8091 $name 16000,32000,64000,100000,$((ctx - 8000)) 3 >> $OUT 2>&1
    $R/.venv/bin/python -I $R/vision.py 8091 $name $R/data/chartqa-test.parquet 200 > $R/vision-$name.jsonl 2>&1
    log "$(tail -1 $R/vision-$name.jsonl | cut -c3-)"
  done
else
  # 5) base pieces skipped in stage 1 (np 2 OOM at 147456/131072), then BFCL repeats
  if up $BASE 131072 2 q4_0; then
    log "base np2 ctx=$UPCTX"
    $R/power.sh $OUT
    python3 -I $R/conc.py 8091 base-np2 1,2 0 >> $OUT 2>&1
    python3 -I $R/conc.py 8091 base-np2 1,2 30000 >> $OUT 2>&1
    bfcl r2-base-prod-1 2 65536; bfcl r2-base-prod-2 2 65536; bfcl r2-base-prod-3 2 65536
  fi
  up $HER 131072 2 q4_0 && { bfcl r2-heretic-prod-2 2 65536; bfcl r2-heretic-prod-3 2 65536; }
  up $BASE 131072 2 q8_0 && { bfcl r2-base-q8kv-1 2 65536; bfcl r2-base-q8kv-2 2 65536; }
  ntfy "Round2: BFCL repeats" "$(grep -E 'bfcl r2' $OUT | cut -c23-)"
  # 6) Terminal-Bench 2 subset
  up $BASE 131072 2 q4_0 && tbench r2-base-prod
  up $HER 131072 2 q4_0 && tbench r2-heretic-prod
fi
down
python3 -I $R/summarize.py > $R/summary.md 2>&1
log "stage $STAGE DONE"
ntfy "Round2 stage $STAGE finished" "$(head -c 3500 $R/summary.md)"
