#!/usr/bin/env bash
# Run by qwen4-watch.timer 3x/day. Looks on Hugging Face for Qwen4-27B:
#  - W4A16/GPTQ/AWQ safetensors -> qwen4-bench-hq (HyperQwen/vLLM, same engine as production; can switch production)
#  - GGUF -> qwen4-bench (llama.cpp quality preview, notification only)
# Also notifies once when the HyperQwen repo mentions Qwen4.
set -u
D=~/llm-eval/qwen4
NTFY=${NTFY_URL:-}
ntfy() { curl -s -H "Title: $1" -H "Tags: ${3:-mag}" -d "$2" "$NTFY" >/dev/null 2>&1; }
log() { echo "$(date '+%F %T') $*" >> $D/watch.log; }
[ -e $D/DONE ] && [ -e $D/DONE_HQ ] && { systemctl --user disable --now qwen4-watch.timer; exit 0; }
systemctl --user is-active -q qwen4-bench qwen4-bench-hq && { log "bench running"; exit 0; }
for u in $(systemctl --user list-units --plain --no-legend 'round*.service' | awk '{print $1}'); do
  case $(systemctl --user show -p ActiveState --value $u) in active|activating) log "$u running, skip"; exit 0;; esac; done
# only when an LLM server is up (not in game mode)
ON=; for u in llama-hq llama-qwen4 llama-qwen llama-qwen-heretic; do systemctl --user is-active -q $u && ON=$u; done
[ -n "$ON" ] || { log "no LLM unit active (game mode?), skip"; exit 0; }

# HyperQwen upstream: notify once when a commit mentions Qwen4
if [ ! -e $D/HQ_NOTIFIED ]; then
  HQC=$(curl -sf -m 30 "https://api.github.com/repos/syv-ai/HyperQwen/commits?per_page=50" | python3 -I -c "
import json, sys
for c in json.load(sys.stdin):
    m = c['commit']['message'].splitlines()[0]
    if 'qwen4' in m.lower().replace(' ', ''): print(c['sha'][:7], m[:100]); break" 2>/dev/null)
  [ -n "$HQC" ] && { log "hyperqwen mentions qwen4: $HQC"; ntfy "HyperQwen: Qwen4 support?" "Commit: $HQC" mag; touch $D/HQ_NOTIFIED; }
fi

# 1) W4A16 safetensors for HyperQwen (preferred path: decides production)
if [ ! -e $D/DONE_HQ ]; then
  W=$(python3 -I - <<'EOF'
import json, re, urllib.request
# only after the official release exists, and only from known quantizers (no finetunes/uncensored repacks)
try: urllib.request.urlopen('https://huggingface.co/api/models/Qwen/Qwen4-27B', timeout=30)
except Exception: raise SystemExit
TRUST = {'qwen', 'intel', 'redhatai', 'dbirks', 'unsloth', 'ista-daslab', 'cpatonn', 'quanttrio', 'nm-testing', 'syv-ai'}
ms = json.load(urllib.request.urlopen('https://huggingface.co/api/models?search=Qwen4-27B&sort=downloads&direction=-1&limit=200', timeout=30))
rank = [r'autoround|w4a16', r'gptq', r'awq']
best = None
for m in ms:
    i = m['id']; low = i.lower()
    if i.split('/')[0].lower() not in TRUST: continue
    if not re.search(r'qwen4(\.\d+)?-27b', low) or re.search(r'gguf|mlx|exl|base|fp8|nvfp4|w8|uncensor|abliterat|heretic|distill', low): continue
    for k, pat in enumerate(rank):
        if re.search(pat, low):
            if best is None or k < best[0]: best = (k, i)
            break
if best: print(best[1])
EOF
)
  if [ -n "$W" ]; then
    log "found W4A16 $W"
    T=$(curl -sf -m 30 "https://ghcr.io/token?scope=repository:syv-ai/hyperqwen:pull" | python3 -I -c "import json,sys;print(json.load(sys.stdin)['token'])" 2>/dev/null)
    HEAD=$(curl -sf -m 30 "https://api.github.com/repos/syv-ai/HyperQwen/commits?per_page=1" | python3 -I -c "import json,sys;print(json.load(sys.stdin)[0]['sha'][:7])" 2>/dev/null)
    TAGS=$(curl -sf -m 30 -H "Authorization: Bearer $T" "https://ghcr.io/v2/syv-ai/hyperqwen/tags/list?n=1000" 2>/dev/null)
    IMG=ghcr.io/syv-ai/hyperqwen:latest; echo "$TAGS" | grep -q "\"sha-$HEAD\"" && IMG=ghcr.io/syv-ai/hyperqwen:sha-$HEAD
    docker pull -q $IMG >> $D/dl-hq.log 2>&1 || { log "pull $IMG failed"; exit 0; }
    [ -e $D/W_NOTIFIED ] || { ntfy "Qwen4-27B W4A16 released!" "Found on HF: $W. Testing on HyperQwen ($IMG): context, ChartQA, speed, BFCL x2 (~3h, server :8080 down)." tada; touch $D/W_NOTIFIED; }
    systemd-run --user --unit=qwen4-bench-hq --collect -E IMG=$IMG bash $D/bench-hq.sh "$W"
    exit 0
  fi
fi
[ -e $D/DONE ] && { log "W4A16 not found yet (GGUF preview done)"; exit 0; }

# 2) GGUF preview on llama.cpp
# repo + quant file pattern (priority: unsloth UD-Q4_K_XL, then official Qwen Q4_K_M)
FOUND=$(python3 -I - <<'EOF'
import json, re, urllib.request
def get(u):
    return json.load(urllib.request.urlopen(u, timeout=30))
cands = []
for author in ('unsloth', 'Qwen'):
    try:
        ms = get(f'https://huggingface.co/api/models?author={author}&search=Qwen4&limit=100')
    except Exception:
        continue
    for m in ms:
        if re.fullmatch(rf'{author}/Qwen4(\.\d+)?-27B(-Instruct)?-GGUF', m['id'], re.I):
            cands.append(m['id'])
for repo in cands:
    try:
        files = [s['rfilename'] for s in get(f'https://huggingface.co/api/models/{repo}')['siblings']]
    except Exception:
        continue
    for pat in ('UD-Q4_K_XL', 'Q4_K_M'):
        if any(pat in f and f.endswith('.gguf') and 'mmproj' not in f.lower() for f in files):
            print(repo, pat); raise SystemExit
EOF
)
if [ -z "$FOUND" ]; then log "not found"; exit 0; fi
log "found $FOUND"
[ -e $D/FOUND_NOTIFIED ] || { ntfy "Qwen4-27B released!" "Found on HF: $FOUND. Quality preview on llama.cpp vs HyperQwen (~3-4h, server :8080 down during the test). Production changes only through the W4A16 version." tada; touch $D/FOUND_NOTIFIED; }
systemd-run --user --unit=qwen4-bench --collect bash $D/bench.sh $FOUND
