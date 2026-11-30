#!/usr/bin/env bash
# Pull pinned HyperQwen image and download + requantize the model (CPU only, needs Internet).
set -u
IMG=ghcr.io/syv-ai/hyperqwen:sha-3d6c954
L=~/llm-eval/round2/hq/prepare.log
echo "# $(date '+%F %T') pull" >> $L
docker pull -q $IMG >> $L 2>&1 || { echo "# FAIL pull" >> $L; exit 1; }
echo "# $(date '+%F %T') prepare" >> $L
docker run --rm --name hq-prepare -e HOME=/cache -v $HOME/models/hyperqwen:/app/models -v hq-cache:/cache \
  --memory 26g $IMG prepare >> $L 2>&1; rc=$?
echo "# $(date '+%F %T') prepare rc=$rc $(du -sh $HOME/models/hyperqwen | cut -f1)" >> $L
