#!/usr/bin/env bash
# Production HyperQwen: vLLM container on internal network (no Internet, no published ports) + host adapter on LAN :8080 with API key.
set -u
CFG=~/llm-eval/round2/hq/hq-prod.env   # MAX_LEN, KV_MEM; optional SPEC, MODEL (path in container), IMG
. $CFG
IMG=${IMG:-ghcr.io/syv-ai/hyperqwen:sha-3d6c954}; SPEC=${SPEC:-dflash2}
MENV=(); [ -n "${MODEL:-}" ] && MENV=(-e MODEL=$MODEL)
docker rm -f hq-prod >/dev/null 2>&1
docker network create --internal hq-net >/dev/null 2>&1
docker run -d --name hq-prod --gpus all --network hq-net --cap-drop ALL --cap-add SYS_NICE --security-opt no-new-privileges \
  --memory 26g --shm-size 16g --pids-limit 8192 -e HOME=/cache -e HF_HUB_OFFLINE=1 -e PREPARE=0 \
  -v $HOME/models/hyperqwen:/app/models -v hq-cache:/cache \
  -e VISION=1 -e SPEC=$SPEC -e CTX=long "${MENV[@]}" -e MAX_SEQS=2 -e DFLASH_MAX_LEN=$MAX_LEN -e MAX_LEN=$MAX_LEN -e KV_MEM=$KV_MEM \
  $IMG single >/dev/null || exit 1
IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' hq-prod)
for _ in $(seq 240); do curl -sf -m 3 http://$IP:18020/health >/dev/null && break
  [ "$(docker inspect -f '{{.State.Running}}' hq-prod 2>/dev/null)" = true ] || { docker logs --tail 40 hq-prod >&2; exit 1; }; sleep 5; done
NAME=$(curl -s http://$IP:18020/v1/models | python3 -I -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
python3 -I ~/llm-eval/round2/hq/prod-adapter.py 8080 $IP:18020 --host=0.0.0.0 --model=$NAME --key-file=$HOME/.config/llama/api-key &
AP=$!
# watchdog: exit (systemd restarts) if container or adapter dies
while sleep 15; do
  kill -0 $AP 2>/dev/null || exit 1
  [ "$(docker inspect -f '{{.State.Running}}' hq-prod 2>/dev/null)" = true ] || { kill $AP; exit 1; }
done
