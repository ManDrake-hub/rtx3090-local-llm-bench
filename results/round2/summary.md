## BFCL (123 tasks, pass count)

| config | runs | mean | sd | exceptions |
|---|---|---|---|---|
| base Q4, KV q8/q8, MTP (Nov 10) | 102 | 102.0 | 0.0 | 0 |
| base Q4, KV q8/q8, DFlash2 | 97 / 98 | 97.5 | 0.7 | 0 |
| base Q4, prod (KV q8/q4, DFlash2) | 100 / 100 / 101 | 100.3 | 0.6 | 1 |
| heretic Q4, prod (KV q8/q4, DFlash2) | 95 / 93 / 96 | 94.7 | 1.5 | 1 |
| HyperQwen W4A16 DFlash2 64k | 104 | 104.0 | 0.0 | 0 |
| HyperQwen W4A16 MTP 150k | 101 | 101.0 | 0.0 | 0 |
| HyperQwen W4A16 DFlash2 131k, vision, 2 seqs | 104 / 102 | 103.0 | 1.4 | 0 |
| GSQ-RCO IQ3_S, llama.cpp, KV q8/q4, DFlash2, 262k np2 | 97 / 97 / 99 | 97.7 | 1.2 | 0 |
| GSQ-RCO IQ3_S, NInfer, KV rk8v4, DFlash2, 262k | 95 | 95.0 | 0.0 | 0 |

## Terminal-Bench 2 subset (14 tasks)

| config | passed | ran | exceptions |
|---|---|---|---|
| qwen38-coder390 | 5 | 13 | 9 |
| r2-base-prod | 6 | 14 | 6 |
| r3-hq-dflash2-long | 8 | 14 | 7 |

## Long-context multi-needle recall (8 needles x 3 trials, thinking off)

| model | depth | recall |
|---|---|---|
| hq-dflash2-fast | 16000 | 24/24 |
| hq-dflash2-fast | 32000 | 24/24 |
| hq-dflash2-fast | 60000 | 24/24 |
| hq-mtp-long | 16000 | 24/24 |
| hq-mtp-long | 32000 | 24/24 |
| hq-mtp-long | 64000 | 24/24 |
| hq-mtp-long | 100000 | 16/24 |
| hq-mtp-long | 142000 | 24/24 |
| hq-dflash2-long | 16000 | 24/24 |
| hq-dflash2-long | 32000 | 24/24 |
| hq-dflash2-long | 64000 | 24/24 |
| hq-dflash2-long | 100000 | 16/24 |
| hq-dflash2-long | 123072 | 16/24 |
| base | 16000 | 24/24 |
| base | 32000 | 24/24 |
| base | 64000 | 24/24 |
| base | 100000 | 16/24 |
| base | 139456 | 8/24 |
| heretic | 16000 | 24/24 |
| heretic | 32000 | 24/24 |
| heretic | 64000 | 24/24 |
| heretic | 100000 | 16/24 |
| heretic | 155840 | 24/24 |
| gsq | 16000 | 24/24 |
| gsq | 32000 | 24/24 |
| gsq | 64000 | 24/24 |
| gsq | 100000 | 24/24 |
| gsq | 150000 | 24/24 |
| gsq | 254144 | 24/24 |

## ChartQA (200 test samples, relaxed accuracy)

- hq-dflash2-long: 165/200
- hq-dflash2-long: 165/200
- base: 164/200
- heretic: 164/200
- hq-d2-163840-kv6.6: 165/200
- gsq: 160/200

## HyperQwen speed (sbench thinking on / conc thinking off)

- hq-dflash2-fast-think codegen depth=114 ttft=0.17s pp=683 tg=169.0 n=1200
- hq-dflash2-fast-think chat depth=119 ttft=0.14s pp=847 tg=132.4 n=1200
- hq-dflash2-fast-think edit depth=2470 ttft=2.11s pp=1169 tg=140.2 n=1200
- hq-dflash2-fast-think codegen depth=30687 ttft=27.20s pp=1128 tg=89.8 n=1200
- hq-dflash2-fast-nothink streams=1 depth~0 aggregate_tg=244.9 per_stream=[244.6] wall=4s
- hq-dflash2-fast-nothink streams=1 depth~30000 aggregate_tg=202.0 per_stream=[201.8] wall=30s
- hq-mtp-long-think codegen depth=113 ttft=0.16s pp=687 tg=115.1 n=1200
- hq-mtp-long-think chat depth=118 ttft=0.14s pp=871 tg=101.1 n=1200
- hq-mtp-long-think edit depth=2469 ttft=1.92s pp=1283 tg=115.9 n=1200
- hq-mtp-long-think codegen depth=30686 ttft=28.50s pp=1077 tg=102.5 n=1200
- hq-mtp-long-think codegen depth=95640 ttft=111.25s pp=860 tg=89.8 n=1200
- hq-mtp-long-nothink streams=1 depth~0 aggregate_tg=149.0 per_stream=[148.9] wall=7s
- hq-mtp-long-nothink streams=1 depth~30000 aggregate_tg=136.4 per_stream=[136.3] wall=33s
- hq-dflash2-long-think codegen depth=114 ttft=0.16s pp=720 tg=122.5 n=1200
- hq-dflash2-long-think chat depth=119 ttft=0.15s pp=783 tg=116.5 n=1200
- hq-dflash2-long-think edit depth=2470 ttft=2.01s pp=1228 tg=133.7 n=1200
- hq-dflash2-long-think codegen depth=30687 ttft=27.37s pp=1121 tg=96.1 n=1200
- hq-dflash2-long-think codegen depth=95641 ttft=109.38s pp=874 tg=83.1 n=1200
- hq-dflash2-long-nothink streams=1 depth~0 aggregate_tg=245.6 per_stream=[245.4] wall=4s
- hq-dflash2-long-nothink streams=1 depth~30000 aggregate_tg=200.7 per_stream=[200.5] wall=31s
- 2026-11-25 03:48:15 hq-dflash2-fast up max_len=65536 vram=22462 MiB power_limit=350.00 W
- 2026-11-25 04:29:01 hq-mtp-long up max_len=150000 vram=22520 MiB power_limit=350.00 W
- -mtp-long	depth~100000	trial=0	FAIL <HTTPError 400: 'Bad Request'>
- 2026-11-25 05:29:30 hq-dflash2-long up max_len=131072 vram=21524 MiB power_limit=350.00 W
- -dflash2-long	depth~100000	trial=0	FAIL <HTTPError 400: 'Bad Request'>
- -dflash2-long	depth~123072	trial=0	FAIL <HTTPError 400: 'Bad Request'>
- 2026-11-30 04:31:08 hq-dflash2-long up max_len=131072 vram=21564 MiB power_limit=350.00 W
- 2026-11-30 14:34:16 hq-dflash2-long up max_len=131072 vram=21562 MiB power_limit=350.00 W
- 2026-11-30 21:54:31 hq-d2-163840-kv6.6 up max_len=163840 vram=23004 MiB power_limit=350.00 W

## Concurrency (prod config, -np 2, thinking off)

- base-np2 streams=1 depth~0 aggregate_tg=146.5 per_stream=[146.4] wall=7s
- base-np2 streams=2 depth~0 aggregate_tg=165.6 per_stream=[85.5, 82.7] wall=13s
- base-np2 streams=1 depth~30000 aggregate_tg=98.3 per_stream=[98.2] wall=34s
- base-np2 streams=2 depth~30000 aggregate_tg=55.6 per_stream=[30.2, 72.1] wall=63s
- base-np2 streams=1 depth~0 aggregate_tg=148.6 per_stream=[148.4] wall=7s
- base-np2 streams=2 depth~0 aggregate_tg=156.0 per_stream=[84.2, 77.9] wall=13s
- base-np2 streams=1 depth~30000 aggregate_tg=116.3 per_stream=[116.2] wall=33s
- base-np2 streams=2 depth~30000 aggregate_tg=53.5 per_stream=[27.9, 67.1] wall=65s

## Power limit (thinking off, single stream)


## Heretic stress test

- 2026-11-23 13:47:37 heretic stress ctx=172032 rc=0 minfree=236 PASS ctx=172032 max_prompt=162762 minfree=236 pid=906630
- 2026-11-23 13:59:48 heretic stress ctx=163840 rc=0 minfree=484 PASS ctx=163840 max_prompt=154537 minfree=484 pid=910762
- 2026-11-23 18:41:23 heretic stress already done, HCTX=163840
- 2026-11-23 23:00:06 heretic stress already done, HCTX=163840
- 2026-11-24 15:15:16 heretic stress already done, HCTX=163840

## Context stress (agentic /v1/messages, tools + image; pass = minfree >= 300 MiB)

- 2026-11-30 04:36:55 stress hq-dflash2-long rc=0 PASS ctx=131072 max_prompt=121552 minfree=2018 pid=2026-11-30T03:28:25.161601865Z/0
- 2026-11-30 14:40:01 stress hq-dflash2-long rc=0 PASS ctx=131072 max_prompt=121552 minfree=2020 pid=2026-11-30T13:32:49.124226869Z/0
- 2026-11-23 13:47:37 heretic stress ctx=172032 rc=0 minfree=236 PASS ctx=172032 max_prompt=162762 minfree=236 pid=906630
- 2026-11-23 13:59:48 heretic stress ctx=163840 rc=0 minfree=484 PASS ctx=163840 max_prompt=154537 minfree=484 pid=910762
- 2026-11-23 13:59:48 heretic CHOSEN 163840
- 2026-11-23 18:41:23 heretic stress already done, HCTX=163840
- 2026-11-23 23:00:06 heretic stress already done, HCTX=163840
- 2026-11-24 15:15:16 heretic stress already done, HCTX=163840
- 2026-11-30 22:02:35 stress hq-d2-163840-kv6.6 rc=0 PASS ctx=163840 max_prompt=154537 minfree=598 pid=2026-11-30T20:51:48.139086476Z/0
- 2026-11-30 22:02:35 CHOSEN hq-d2-163840-kv6.6 minfree=598
- 2026-11-29 22:52:57 stress ctx=262144 rc=0 minfree=1498 PASS ctx=262144 max_prompt=185127 minfree=1498 pid=pid:53348
- 2026-11-29 22:52:57 CTX CHOSEN 262144
- 2026-11-30 20:27:48 stress ctx=262144 rc=1 minfree=? 
- 2026-11-30 20:29:10 stress ctx=196608 rc=1 minfree=? 
- 2026-11-30 20:30:33 stress ctx=147456 rc=1 minfree=? 
- 2026-11-30 20:30:33 CTX CHOSEN 131072
- 2026-11-30 21:08:31 stress ctx=262144 rc=0 minfree=1828 PASS ctx=262144 max_prompt=185176 minfree=1828 pid=2026-11-30T20:01:12.521579953Z/0
- 2026-11-30 21:08:31 CTX CHOSEN 262144

## Engine speed comparison (mean tg, think on + nothink)

- 2026-11-29 21:40:25 speed gsq-prod-none mean_tg=39,6
- 2026-11-29 21:44:20 speed gsq-prod-dflash2 mean_tg=68,6
- 2026-11-29 21:48:50 speed gsq-prod-dspark-e mean_tg=52,2
- 2026-11-29 21:53:29 speed gsq-prod-dspark-e0 mean_tg=47,4
- 2026-11-29 21:57:50 speed gsq-prod-dspark-a mean_tg=55,6
- 2026-11-29 22:02:14 speed gsq-prod-mtp3 mean_tg=56,4
- 2026-11-29 22:06:33 speed gsq-prod-mtp4 mean_tg=59,4
- 2026-11-29 22:10:41 speed gsq-next-dflash2 mean_tg=62,2
- 2026-11-29 22:15:11 speed gsq-next-dspark-e mean_tg=51,6
- 2026-11-29 22:19:39 speed gsq-next-dspark-e0 mean_tg=52,8
- 2026-11-29 22:23:54 speed gsq-next-dspark-a mean_tg=58,6
- 2026-11-29 22:28:15 speed gsq-next-mtp3 mean_tg=59,2
- 2026-11-29 22:32:29 speed gsq-next-mtp4 mean_tg=64,0
- 2026-11-29 22:36:19 speed udq4-next-dflash2 mean_tg=74,0
- 2026-11-29 22:36:19 BEST prod dflash2 mean_tg=68,6
- 2026-11-30 01:41:06 resume: speed sweep already done, BEST prod dflash2
- 2026-11-30 20:22:56 speed ni-mtp3 mean_tg=89.6
- 2026-11-30 20:26:26 speed ni-dflash25 mean_tg=95.6
- 2026-11-30 20:26:26 BEST dflash2 5 mean_tg=95.6
- 2026-11-30 21:01:09 speed skipped, reuse BEST dflash2 5
- 2026-11-30 21:01:09 BEST dflash2 5 mean_tg=95.6
