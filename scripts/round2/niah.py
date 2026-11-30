#!/usr/bin/env python3
"""Multi-needle retrieval at depth. 8 random facts hidden at random positions in source-code filler;
the model must list all of them. Usage: niah.py <port> <label> <depths comma> [trials] [keyfile]"""
import json, os, random, re, sys, time, glob, urllib.request, urllib.error
PORT, LABEL = sys.argv[1], sys.argv[2]
DEPTHS = [int(x) for x in sys.argv[3].split(',')]
TRIALS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
KEY = open(os.path.expanduser(sys.argv[5])).read().strip() if len(sys.argv) > 5 else ''
SRC = ''.join(open(f, errors='ignore').read() for f in sorted(glob.glob(os.path.expanduser('~/llama.cpp-prod/src/*.cpp'))))
WORDS = ['amber', 'basalt', 'cobalt', 'dune', 'ember', 'fjord', 'garnet', 'harbor', 'indigo', 'juniper', 'kestrel', 'lagoon',
         'marble', 'nimbus', 'onyx', 'pylon', 'quartz', 'raven', 'sierra', 'tundra', 'umber', 'vortex', 'willow', 'zephyr']


def tokens(n_chars_prompt):
    return n_chars_prompt / 3.3


def run(depth, trial, shrink=1.0):
    rnd = random.Random(depth * 100 + trial)
    keys = rnd.sample(WORDS, 8)
    facts = {k: str(rnd.randint(1000, 9999)) for k in keys}
    n = int(depth * 3.3 * shrink)
    start = rnd.randint(0, max(0, len(SRC) - n - 1))
    hay = SRC[start:start + n]
    pos = sorted(rnd.sample(range(len(hay)), 8))
    out, last = [], 0
    for p, k in zip(pos, keys):
        p = hay.rfind('\n', 0, p) + 1 or p
        out.append(hay[last:p]); out.append(f'// NOTE: the access code for project {k.upper()} is {facts[k]}.\n'); last = p
    out.append(hay[last:])
    q = ('\n\nThe text above contains several lines of the form "NOTE: the access code for project X is N". '
         'List every project and its access code, one per line as "PROJECT: CODE". Output nothing else.')
    b = {'model': 'x', 'temperature': 0, 'max_tokens': 400, 'chat_template_kwargs': {'enable_thinking': False},
         'messages': [{'role': 'user', 'content': ''.join(out) + q}]}
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(b).encode(),
                                 {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    ans = r['choices'][0]['message'].get('content') or ''
    got = {m.group(1).lower(): m.group(2) for m in re.finditer(r'([A-Za-z]+)\W+(\d{4})', ans)}
    hit = sum(got.get(k) == v for k, v in facts.items())
    fake = sum(1 for k in got if k not in facts)
    print(f'{LABEL}\tdepth={r["usage"]["prompt_tokens"]}\ttrial={trial}\trecall={hit}/8\textra={fake}\t{time.time() - t:.0f}s', flush=True)
    return hit


for d in DEPTHS:
    tot = 0
    for t in range(TRIALS):
        try:
            for sh in (1.0, 0.88, 0.76, 0.64):
                try: tot += run(d, t, sh); break
                except urllib.error.HTTPError as e:
                    if e.code != 400 or sh == 0.64: raise
        except Exception as e: print(f'{LABEL}\tdepth~{d}\ttrial={t}\tFAIL {e!r}', flush=True)
    print(f'# {LABEL} depth~{d} recall={tot}/{8 * TRIALS}', flush=True)
