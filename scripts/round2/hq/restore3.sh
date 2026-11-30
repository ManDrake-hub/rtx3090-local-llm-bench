#!/usr/bin/env bash
docker rm -f hq >/dev/null 2>&1; docker network rm hq-net >/dev/null 2>&1
pkill -f 'hq/adapter.py' ; bash ~/llm-eval/round2/restore.sh
