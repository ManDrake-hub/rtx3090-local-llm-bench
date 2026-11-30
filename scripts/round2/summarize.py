#!/usr/bin/env python3
"""Round 2 summary: BFCL (with repeats), Terminal-Bench subset, long-context recall, ChartQA, concurrency, heretic stress."""
import glob, json, os, re, statistics
H = os.path.expanduser('~/llm-eval'); R = f'{H}/round2'; A = f'{H}/agentic/jobs'


def job(bench, name):
    p = t = e = 0
    for f in glob.glob(f'{A}/{bench}/{name}/*/result.json'):
        d = json.load(open(f)); t += 1
        r = ((d.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        p += r is not None and float(r) >= 1; e += bool(d.get('exception_info'))
    return p, t, e


print('## BFCL (123 tasks, pass count)\n\n| config | runs | mean | sd | exceptions |\n|---|---|---|---|---|')
groups = {'base Q4, KV q8/q8, MTP (Nov 10)': ['qwen38-q4-mtp'], 'base Q4, KV q8/q8, DFlash2': ['r2-base-q8kv-1', 'r2-base-q8kv-2'],
          'base Q4, prod (KV q8/q4, DFlash2)': [f'r2-base-prod-{i}' for i in (1, 2, 3)],
          'heretic Q4, prod (KV q8/q4, DFlash2)': [f'r2-heretic-prod-{i}' for i in (1, 2, 3)],
          'HyperQwen W4A16 DFlash2 64k': ['r2-hq-dflash2-fast'], 'HyperQwen W4A16 MTP 150k': ['r2-hq-mtp-long'],
          'HyperQwen W4A16 DFlash2 131k, vision, 2 seqs': ['r3-hq-dflash2-long-1', 'r3-hq-dflash2-long-2'],
          'GSQ-RCO IQ3_S, llama.cpp, KV q8/q4, DFlash2, 262k np2': [f'gsq-iq3s-{i}' for i in (1, 2, 3)],
          'GSQ-RCO IQ3_S, NInfer, KV rk8v4, DFlash2, 262k': ['ninfer-gsq-1']}
for g, names in groups.items():
    res = [job('bfcl', n) for n in names]; res = [r for r in res if r[1] >= 120]
    if not res: continue
    ps = [r[0] for r in res]
    print(f'| {g} | {" / ".join(map(str, ps))} | {statistics.mean(ps):.1f} | {statistics.stdev(ps) if len(ps) > 1 else 0:.1f} | {sum(r[2] for r in res)} |')
print('\n## Terminal-Bench 2 subset (14 tasks)\n\n| config | passed | ran | exceptions |\n|---|---|---|---|')
for n in ('qwen38-coder390', 'r2-base-prod', 'r2-heretic-prod', 'r3-hq-dflash2-long'):
    p, t, e = job('tbench2', n)
    if t: print(f'| {n} | {p} | {t} | {e} |')
txt = ''.join(open(f).read() for f in sorted(glob.glob(f'{R}/stage*.tsv') + glob.glob(f'{R}/hq/stage*.tsv'))
              + [f'{R}/hq/ctx163.tsv', f'{H}/gsq/run.tsv', f'{H}/ninfer/run.tsv'] if os.path.exists(f))
print('\n## Long-context multi-needle recall (8 needles x 3 trials, thinking off)\n\n| model | depth | recall |\n|---|---|---|')
for m in re.finditer(r'^# (\S+) depth~(\d+) recall=(\d+/\d+)', txt, re.M): print(f'| {m[1]} | {m[2]} | {m[3]} |')
print('\n## ChartQA (200 test samples, relaxed accuracy)\n')
for m in re.finditer(r'^# \S+ \S+ (\S+) chartqa relaxed_acc=(\d+/\d+)', txt, re.M): print(f'- {m[1]}: {m[2]}')
print('\n## HyperQwen speed (sbench thinking on / conc thinking off)\n')
for l in txt.splitlines():
    if l.startswith('hq-') and ('tg=' in l or 'aggregate_tg' in l or 'up max_len' in l): print('- ' + l.replace('\t', ' '))
for l in txt.splitlines():
    if 'hq-' in l and ('up max_len' in l or 'FAIL' in l): print('- ' + l[2:])
print('\n## Concurrency (prod config, -np 2, thinking off)\n')
for l in txt.splitlines():
    if '\tstreams=' in l and l.startswith('base'): print('- ' + l.replace('\t', ' '))
print('\n## Power limit (thinking off, single stream)\n')
for l in txt.splitlines():
    if l.startswith('power '): print('- ' + l)
print('\n## Heretic stress test\n')
for l in txt.splitlines():
    if 'heretic stress' in l or 'no ctx passed' in l: print('- ' + l[2:])
print('\n## Context stress (agentic /v1/messages, tools + image; pass = minfree >= 300 MiB)\n')
for l in txt.splitlines():
    if l.startswith('# ') and (' stress ' in l or 'CHOSEN' in l): print('- ' + l[2:200])
print('\n## Engine speed comparison (mean tg, think on + nothink)\n')
for l in txt.splitlines():
    if l.startswith('# ') and (' speed ' in l or ' BEST ' in l): print('- ' + l[2:200])
