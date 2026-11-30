#!/usr/bin/env bash
# Qwen4-27B W4A16 on HyperQwen (vLLM) vs production HyperQwen Qwen3.8. Args: <hf_repo>. Run by watch.sh.
# Container: internal network (no Internet), no published ports, caps dropped, RAM capped.
set -u
R=~/llm-eval/round2; H=$R/hq; A=~/llm-eval/agentic; OUT=~/llm-eval/qwen4/bench-hq.tsv
IMG=${IMG:-ghcr.io/syv-ai/hyperqwen:sha-3d6c954}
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

D=~/llm-eval/qwen4; REPO=$1
NAME=$(basename "$REPO"); MD=$HOME/models/hyperqwen/$NAME
ENVF=$H/hq-prod.env
GC=~/gamectl/config.json
PREV=; for u in llama-hq llama-qwen4 llama-qwen llama-qwen-heretic; do systemctl --user is-active -q $u && { PREV=$u; break; }; done
[ -n "$PREV" ] || { log "SKIP: no LLM unit active (game mode?)"; exit 1; }
restore() {
  stop_hq; docker network rm hq-net >/dev/null 2>&1
  systemctl --user daemon-reload; systemctl --user start $PREV
  log "restored $PREV ($(systemctl --user is-active $PREV))"
}
trap restore EXIT
fail() { log "FAIL: $1"; ntfy "Qwen4 HyperQwen: problem" "$1
Production unchanged. Retrying at the next check."; exit 1; }
log "start $REPO image=$IMG (prod $PREV)"

# 1) download (resumable, safetensors only)
hf download "$REPO" --local-dir "$MD" >> $D/dl-hq.log 2>&1 || fail "download failed ($REPO)"
[ -e "$MD/config.json" ] || fail "config.json missing in $REPO"
MTP=$(python3 -I -c "import json,sys;c=json.load(open(sys.argv[1]));t=c.get('text_config',c);print(t.get('num_nextn_predict_layers') or t.get('mtp_num_hidden_layers') or 0)" "$MD/config.json" 2>/dev/null)
log "downloaded $(du -sh "$MD" | cut -f1) mtp_layers=${MTP:-?}"

systemctl --user stop llama-hq llama-qwen4 llama-qwen llama-qwen-heretic; sleep 5
docker network create --internal hq-net >/dev/null 2>&1

# 2) boot + max context with vision (agentic stress, >= 300 MiB free). DFlash2 drafter is Qwen3.8-only: MTP or no spec.
SPECS="off"; [ "${MTP:-0}" -gt 0 ] 2>/dev/null && SPECS="mtp off"
CH=
for sp in $SPECS; do
  for cfg in "163840 6.6" "147456 5.9" "131072 5.2"; do
    read -r len kv <<< "$cfg"; km=$(awk -v k=$kv 'BEGIN{printf "%d", k*1073741824}')
    l=q4-$sp-$len
    start_hq $l VISION=1 SPEC=$sp CTX=long MAX_SEQS=2 MODEL=/app/models/$NAME MAX_LEN=$len DFLASH_MAX_LEN=$len KV_MEM=$km || continue
    checks $l
    mf=$(grep -oP '^PASS.*minfree=\K[0-9]+' $H/stress-$l.log | tail -1)
    if [ -n "$mf" ] && [ "$mf" -ge 300 ]; then CH="$sp $len $km"; log "CHOSEN $l minfree=$mf"; break 2; fi
  done
done
[ -n "$CH" ] || fail "Qwen4 does not start or fails the stress test on HyperQwen ($IMG): $(grep -h 'FAIL boot' $OUT | tail -1 | cut -c1-200)"
read -r SP LEN KM <<< "$CH"
ntfy "Qwen4 on HyperQwen: running" "spec=$SP ctx=$LEN, $(grep -E 'chartqa' $OUT | tail -1 | cut -c23-)"

# 3) speed (same metric as production) + BFCL x2 on the chosen config (still running)
python3 -I ~/llm-eval/hyperink/sbench.py 8091 q4hq-think 0,32000,100000 >> $OUT 2>&1
bfcl q4hq-1; bfcl q4hq-2
cnt() { python3 -I - "$1" <<'PY'
import glob, json, sys
p = 0
for t in glob.glob(f'{sys.argv[1]}/*/result.json'):
    try:
        r = (json.load(open(t)).get('verifier_result') or {}).get('rewards', {}).get('reward')
        p += r is not None and float(r) >= 1
    except Exception: pass
print(p)
PY
}
N1=$(cnt $A/jobs/bfcl/q4hq-1); N2=$(cnt $A/jobs/bfcl/q4hq-2); BN=$(( (N1 + N2 + 1) / 2 ))
O1=$(cnt $A/jobs/bfcl/r3-hq-dflash2-long-1); O2=$(cnt $A/jobs/bfcl/r3-hq-dflash2-long-2); BO=$(( (O1 + O2 + 1) / 2 ))
CQ=$(grep -oP 'chartqa relaxed_acc=\K[0-9]+' $OUT | tail -1)
TG=$(grep -P '^q4hq-think\tcodegen\tdepth=1' $OUT | tail -1 | grep -oP 'tg=\K[0-9.]+')
touch $D/DONE_HQ
SUMMARY="BFCL: Qwen4 $N1/$N2 vs HyperQwen Qwen3.8 $O1/$O2
ChartQA: Qwen4 ${CQ:-?}/200 vs 165 | codegen tg: ${TG:-?} vs 122.5 | ctx $LEN vs 163840 | spec $SP"
log "result $(echo $SUMMARY | tr '\n' ' ')"

# 4) decide: same engine, so quality decides (speed and context shown in the notification)
if [ "$BN" -ge $((BO + 2)) ] && [ "${CQ:-0}" -ge 158 ]; then
  cp $ENVF $ENVF.bak-preqwen4
  cat > $ENVF <<ENV
MAX_LEN=$LEN
KV_MEM=$KM
SPEC=$SP
MODEL=/app/models/$NAME
IMG=$IMG
ENV
  systemctl --user disable -q llama-qwen4 2>/dev/null; systemctl --user enable -q llama-hq; PREV=llama-hq
  python3 -I - "$GC" "$LEN" <<'PY'
import json, sys
p, ctx = sys.argv[1], int(sys.argv[2]); c = json.load(open(p))
for m in c['modes']:
    if m.get('unit') == 'llama-hq.service': m.update(label='Qwen4 27B', sub=f'HyperQwen vLLM W4A16 · {ctx // 1024}k ctx · :8080')
json.dump(c, open(p, 'w'), indent=2, ensure_ascii=False)
PY
  systemctl --user restart gamectl
  log "WINNER Qwen4 on HyperQwen -> hq-prod.env switched (backup .bak-preqwen4)"
  ntfy "Qwen4 WINS - production updated" "$SUMMARY
llama-hq now runs Qwen4 (ctx $LEN). Clients: contextWindow $LEN. Rollback: cp $ENVF.bak-preqwen4 $ENVF && systemctl --user restart llama-hq"
else
  log "Qwen4 on HyperQwen not better -> production unchanged"
  ntfy "Qwen4 on HyperQwen not better" "$SUMMARY
Production unchanged. Model in $MD (safe to delete)."
fi
log "DONE"
