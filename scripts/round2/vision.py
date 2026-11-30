#!/usr/bin/env python3
"""ChartQA (test split, human + augmented) sample: relaxed accuracy (5% numeric tolerance, exact match otherwise).
Usage: vision.py <port> <label> <parquet> [n] [keyfile]   (run with the round2 venv: needs pyarrow)"""
import base64, json, os, random, re, sys, time, urllib.request
import pyarrow.parquet as pq
PORT, LABEL, PQ = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 200
KEY = open(os.path.expanduser(sys.argv[5])).read().strip() if len(sys.argv) > 5 else ''
t = pq.read_table(PQ).to_pylist()
rows = random.Random(0).sample(t, N)


def norm(s):
    return s.strip().strip('.').lower().replace(',', '').replace('%', '').replace('$', '')


def ok(pred, gold):
    p, g = norm(pred), norm(gold)
    try:
        gf, pf = float(g), float(p)
        return abs(pf - gf) <= 0.05 * abs(gf) if gf else pf == 0
    except ValueError:
        return p == g


good = done = 0
for i, r in enumerate(rows):
    img = r['image']['bytes'] if isinstance(r['image'], dict) else r['image']
    gold = r['label'][0] if isinstance(r['label'], list) else r['label']
    b = {'model': 'x', 'temperature': 0, 'max_tokens': 64, 'chat_template_kwargs': {'enable_thinking': False},
         'messages': [{'role': 'user', 'content': [
             {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(img).decode()}},
             {'type': 'text', 'text': r['query'] + '\nAnswer with a single word or number only.'}]}]}
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(b).encode(),
                                 {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
    try:
        ans = json.load(urllib.request.urlopen(req, timeout=600))['choices'][0]['message'].get('content') or ''
    except Exception as e:
        print(f'{LABEL}\t{i}\tFAIL {e!r}', flush=True); continue
    ans = ans.strip().split('\n')[-1]
    done += 1; good += ok(ans, gold)
    print(json.dumps({'i': i, 'q': r['query'], 'gold': gold, 'pred': ans, 'ok': ok(ans, gold)}), flush=True)
print(f'# {LABEL} chartqa relaxed_acc={good}/{done}', flush=True)
