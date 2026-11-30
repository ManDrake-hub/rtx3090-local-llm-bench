#!/usr/bin/env bash
# Round 3 (stage 4): HyperQwen production candidates. Vision on, ChartQA, agentic stress via /v1/messages, BFCL repeats, Terminal-Bench 2.
# Container: internal network (no Internet), no published ports, caps dropped, RAM capped.
set -u
R=~/llm-eval/round2; H=$R/hq; A=~/llm-eval/agentic; OUT=$H/ctx163.tsv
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


TB=(break-filter-js-from-html gpt2-codegolf largest-eigenval llm-inference-batching-scheduler merge-diff-arc-agi-task
    modernize-scientific-stack password-recovery path-tracing-reverse portfolio-optimization pytorch-model-cli regex-chess
    reshard-c4-data winning-avg-corewars write-compressor)
tbench() { # job-name
  local inc=(); for t in "${TB[@]}"; do inc+=(-i "$t"); done
  [ -e $A/jobs/tbench2/$1/DONE ] && return
  local mi='{"max_input_tokens":60000,"max_output_tokens":15000,"input_cost_per_token":0,"output_cost_per_token":0}'
  harbor run -d terminal-bench@2.0 "${inc[@]}" -a terminus-2 -m openai/local --ak api_base=http://127.0.0.1:8092/v1 --ak temperature=0.6 \
    --ak record_terminal_session=false --ak "model_info=$mi" --agent-timeout-multiplier 2 -n 2 \
    -o $A/jobs/tbench2 --job-name $1 -y -q > $A/jobs/tbench2/$1.log 2>&1 < /dev/null
  log "tbench2 $1 rc=$? $(grep -oE 'Mean: [0-9.]+' $A/jobs/tbench2/$1.log | tail -1)"; touch $A/jobs/tbench2/$1/DONE
}
checks() { # label: vision accuracy + agentic stress (Anthropic /v1/messages, tools, image) at max_len
  local l=$1
  $R/.venv/bin/python -I $R/vision.py 8091 $l $R/data/chartqa-test.parquet 200 > $H/vision-$l.jsonl 2>&1
  log "$(tail -1 $H/vision-$l.jsonl | cut -c3-)"
  UNIT=docker:hq STRESS_URL=http://127.0.0.1:8091/v1/messages timeout 3h python3 -I ~/llm-eval/stress.py $ML > $H/stress-$l.log 2>&1
  log "stress $l rc=$? $(grep -E '^(PASS|FAIL)' $H/stress-$l.log | tail -1 | cut -c1-180)"
  log "$(grep -E '^(vision|tool) answer' $H/stress-$l.log | tr '\n' ' ' | cut -c1-200)"
}
# start a config with vision; if it does not boot, retry text-only
start_v() { local l=$1; shift; start_hq $l VISION=1 "$@" || { log "$l: VISION=1 failed, retry text-only"; start_hq $l-novis "$@"; }; }

# wait for the round4 chain to finish
while ( for u in round4 round4-ninfer; do s=$(systemctl --user show -p ActiveState --value $u); [ "$s" = active ] || [ "$s" = activating ] && exit 0; done; exit 1 ); do sleep 60; done
sleep 30
: > $R/ACTIVE_UNIT
for u in llama-hq llama-qwen llama-qwen-heretic; do systemctl --user is-active -q $u && echo $u > $R/ACTIVE_UNIT; done
[ -s $R/ACTIVE_UNIT ] || { log "SKIP: no LLM unit active"; exit 0; }
log "ctx163 start"; ntfy "HQ 163k started" "HyperQwen dflash2 vision, 163k context test. :8080 down ~1h."
systemctl --user stop llama-hq llama-qwen llama-qwen-heretic; sleep 5
docker network create --internal hq-net >/dev/null 2>&1
G=1073741824
for cfg in "163840 6.6" "163840 6.3" "147456 5.9"; do
  read -r len kv <<< "$cfg"; km=$(awk -v k=$kv -v g=$G 'BEGIN{printf "%d", k*g}')
  l=hq-d2-$len-kv$kv
  start_hq $l VISION=1 SPEC=dflash2 CTX=long MAX_SEQS=2 DFLASH_MAX_LEN=$len MAX_LEN=$len KV_MEM=$km || continue
  docker logs hq 2>&1 | grep -iE "KV cache size|maximum concurrency|effective-config" | tail -3 | sed 's/^/# /' >> $OUT
  checks $l
  mf=$(grep -oP '^PASS.*minfree=\K[0-9]+' $H/stress-$l.log | tail -1)
  if [ -n "$mf" ] && [ "$mf" -ge 300 ]; then log "CHOSEN $l minfree=$mf"; break; fi
done
docker logs hq > $H/container-ctx163.log 2>&1
stop_hq
log "ctx163 DONE"
ntfy "HQ 163k finished" "$(grep -E '^# .*(up |relaxed|stress|CHOSEN|FAIL)' $OUT | cut -c23- | cut -c1-160)"
