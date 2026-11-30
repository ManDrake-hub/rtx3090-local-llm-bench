#!/usr/bin/env python3
"""Aggregate decode throughput with K parallel streams (same prompt kind, unique nonce each).
Usage: conc.py <port> <label> <k comma> <depth> [keyfile]"""
import json, os, sys, threading, time, urllib.request
PORT, LABEL, KS, DEPTH = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4])
KEY = open(os.path.expanduser(sys.argv[5])).read().strip() if len(sys.argv) > 5 else ''
CODE = open(os.path.expanduser('~/llm-eval/eval.py')).read()
P = 'Write a Python module implementing an LRU cache with TTL expiry, thread safety, and a decorator interface. Include docstrings and pytest tests.'


def one(i, res):
    fill = ''
    if DEPTH:
        while len(fill) < DEPTH * 3.3: fill += CODE
        fill = fill[:int(DEPTH * 3.3)] + '\n\n'
    b = {'model': 'x', 'temperature': 0.6, 'max_tokens': 1000, 'stream': True, 'stream_options': {'include_usage': True},
         'chat_template_kwargs': {'enable_thinking': False},
         'messages': [{'role': 'user', 'content': f'[{time.time_ns()}-{i}]\n' + fill + P}]}
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(b).encode(),
                                 {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
    first = last = None; n = 0
    for line in urllib.request.urlopen(req, timeout=3600):
        if not line.startswith(b'data: ') or b'[DONE]' in line: continue
        o = json.loads(line[6:])
        if o.get('usage'): n = o['usage'].get('completion_tokens', 0)
        if any((c.get('delta') or {}).get('content') for c in o.get('choices', [])):
            last = time.time(); first = first or last
    res[i] = (first, last, n)


for k in KS:
    res = {}; th = [threading.Thread(target=one, args=(i, res)) for i in range(k)]
    t0 = time.time(); [x.start() for x in th]; [x.join() for x in th]
    toks = sum(r[2] for r in res.values()); span = max(r[1] for r in res.values()) - min(r[0] for r in res.values())
    per = [round((r[2] - 1) / max(r[1] - r[0], 1e-6), 1) for r in res.values()]
    print(f'{LABEL}\tstreams={k}\tdepth~{DEPTH}\taggregate_tg={toks / span:.1f}\tper_stream={per}\twall={time.time() - t0:.0f}s', flush=True)
