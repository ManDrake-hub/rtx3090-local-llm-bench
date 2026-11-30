#!/usr/bin/env bash
# Round 2 stage 3: Qwen3.8-27B on HyperQwen (patched vLLM 0.33, W4A16 AutoRound) vs llama.cpp prod. Report only.
# Container: internal network (no Internet), no published ports, caps dropped, RAM capped.
set -u
R=~/llm-eval/round2; H=$R/hq; A=~/llm-eval/agentic; OUT=$H/stage3.tsv
IMG=ghcr.io/syv-ai/hyperqwen:sha-3d6c954
NTFY=${NTFY_URL:-}
export OPENAI_API_KEY=sk-local PATH=$HOME/.local/bin:$HOME/miniconda3/bin:$PATH
log() { echo "# $(date '+%F %T') $*" >> "$OUT"; }
ntfy() { curl -s -H "Title: $1" -H "Tags: bar_chart" -d "$2" "$NTFY" >/dev/null 2>&1; }
APIDS=
stop_hq() { kill $APIDS 2>/dev/null; APIDS=; docker rm -f hq >/dev/null 2>&1; sleep 3; }
start_hq() { # label env...
  local label=$1; shift; stop_hq
  local envs=(); for e in "$@"; do envs+=(-e "$e"); done
  docker run -d --name hq --gpus all --network hq-net --cap-drop ALL --cap-add SYS_NICE --security-opt no-new-privileges \
    --memory 26g --shm-size 16g --pids-limit 8192 -e HOME=/cache -e HF_HUB_OFFLINE=1 -e PREPARE=0 \
    -v $HOME/models/hyperqwen:/app/models -v hq-cache:/cache "${envs[@]}" $IMG single > /dev/null 2>> $OUT || { log "$label docker run FAIL"; return 1; }
  IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' hq)
  local ok=0; for _ in $(seq 240); do curl -sf -m 3 http://$IP:18020/health >/dev/null && { ok=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' hq 2>/dev/null)" = true ] || break; sleep 5; done
  if [ $ok = 0 ]; then docker logs --tail 80 hq > $H/fail-$label.log 2>&1; log "$label FAIL boot: $(grep -E 'Error|error' $H/fail-$label.log | tail -1 | cut -c1-200)"; return 1; fi
  NAME=$(curl -s http://$IP:18020/v1/models | python3 -I -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
  ML=$(curl -s http://$IP:18020/v1/models | python3 -I -c 'import json,sys;print(json.load(sys.stdin)["data"][0].get("max_model_len"))')
  python3 -I $H/adapter.py 8091 $IP:18020 --model=$NAME < /dev/null & APIDS="$APIDS $!"
  python3 -I $H/adapter.py 8092 $IP:18020 --fill --model=$NAME < /dev/null & APIDS="$APIDS $!"
  sleep 2; log "$label up max_len=$ML vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) power_limit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
}
bench() { # label
  local l=$1 d="0,32000"; [ "${ML:-0}" -gt 110000 ] && d="0,32000,100000"
  python3 -I ~/llm-eval/hyperink/sbench.py 8091 $l-think $d >> $OUT 2>&1
  python3 -I $R/conc.py 8091 $l-nothink 1 0 >> $OUT 2>&1
  python3 -I $R/conc.py 8091 $l-nothink 1 30000 >> $OUT 2>&1
  local nd="16000,32000,60000"; [ "${ML:-0}" -gt 110000 ] && nd="16000,32000,64000,100000,$((ML - 8000))"
  python3 -I $R/niah.py 8091 $l $nd 3 >> $OUT 2>&1
}
bfcl() { # job-name
  [ -e $A/jobs/bfcl/$1/DONE ] && return
  local mi='{"max_input_tokens":60000,"max_output_tokens":15000,"input_cost_per_token":0,"output_cost_per_token":0}'
  harbor run -d bfcl_parity@1.0 -a terminus-2 -m openai/local --ak api_base=http://127.0.0.1:8092/v1 --ak temperature=0.6 \
    --ak record_terminal_session=false --ak "model_info=$mi" --agent-timeout-multiplier 2 -n 2 \
    -o $A/jobs/bfcl --job-name $1 -y -q > $A/jobs/bfcl/$1.log 2>&1 < /dev/null
  log "bfcl $1 rc=$? $(grep -oE 'Mean: [0-9.]+' $A/jobs/bfcl/$1.log | tail -1)"; touch $A/jobs/bfcl/$1/DONE
}

while systemctl --user is-active -q qwen4-bench round2-stage1 round2-stage2; do sleep 60; done
: > $R/ACTIVE_UNIT
for u in llama-qwen llama-qwen-heretic; do systemctl --user is-active -q $u && echo $u > $R/ACTIVE_UNIT; done
[ -s $R/ACTIVE_UNIT ] || { log "SKIP: no LLM unit active"; ntfy "Round2 stage 3 skipped" "GPU busy or server off. Restart by hand."; exit 0; }
[ -e $HOME/models/hyperqwen/Qwen3.8-27B-W4A16-AutoRound/config.json ] || { log "SKIP: model not prepared"; ntfy "Round2 stage 3 skipped" "HyperQwen model not prepared."; exit 0; }
log "stage 3 start (was $(cat $R/ACTIVE_UNIT))"; ntfy "Round2 stage 3 started" "HyperQwen, :8080 down ~3-4h."
( while sleep 60; do find $A/jobs -type f -size +1G \( -name '*.pane' -o -name '*.cast' -o -name '*.txt' \) -exec truncate -s 0 {} \; ; done ) &
systemctl --user stop llama-qwen llama-qwen-heretic; sleep 5
docker network create --internal hq-net >/dev/null 2>&1

start_hq hq-dflash2-fast SPEC=dflash2 PREFIX_CACHE=1 MAX_SEQS=2 && { bench hq-dflash2-fast; bfcl r2-hq-dflash2-fast; }
start_hq hq-mtp-long SPEC=mtp CTX=long MAX_SEQS=2 && { bench hq-mtp-long; bfcl r2-hq-mtp-long; }
start_hq hq-dflash2-long SPEC=dflash2 CTX=long MAX_SEQS=1 && bench hq-dflash2-long
docker logs hq > $H/container-last.log 2>&1
stop_hq
python3 -I $R/summarize.py > $R/summary.md 2>&1
log "stage 3 DONE"
ntfy "Round2 stage 3 finished" "$(grep -vE '^#|^\{' $OUT | cut -f1-6 | tr '\t' ' ' | head -30)
$(grep '^# bfcl' $OUT | cut -c23-)"
