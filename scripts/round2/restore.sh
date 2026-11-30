#!/usr/bin/env bash
# ExecStopPost: runs even if the stage is killed. Undo an unfinished heretic ctx change, restart the server that was active.
R=~/llm-eval/round2; HU=~/.config/systemd/user/llama-qwen-heretic.service
pkill -f 'llama-server.*--port 8091' ; pkill -f 'proxy.py 8092 8091'
sudo -n /usr/bin/nvidia-smi -pl 350 >/dev/null 2>&1
if [ ! -e $R/HERETIC_OK ] && [ -e $HU.bak-preround2 ]; then cp $HU.bak-preround2 $HU; systemctl --user daemon-reload; fi
U=$(cat $R/ACTIVE_UNIT 2>/dev/null); [ -n "$U" ] || exit 0
sleep 5; systemctl --user start "$U"; : > $R/ACTIVE_UNIT
for f in $R/stage*.tsv; do [ -e "$f" ] && [ "$f" -nt $R/run.sh ] && echo "# $(date '+%F %T') restored $U" >> "$f"; done
