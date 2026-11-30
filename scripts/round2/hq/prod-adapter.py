#!/usr/bin/env python3
"""127.0.0.1:<listen> -> vLLM container. Rewrites model name (--model=NAME), maps `reasoning` -> `reasoning_content`,
and (like agentic/proxy.py) copies reasoning into empty content only on the --fill port.
Usage: adapter.py <listen> <upstream host:port> [--fill] [--host=0.0.0.0] [--key-file=PATH]"""
import json, sys, urllib.request, urllib.error
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
LISTEN, UP, FILL = int(sys.argv[1]), sys.argv[2], '--fill' in sys.argv
NAME = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), "x")
HOST = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--host=")), "127.0.0.1")
KF = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--key-file=")), None)
KEY = open(KF).read().strip() if KF else None


def keep_last_image(msgs):
    """vLLM here accepts one image per prompt (--limit-mm-per-prompt): keep the newest image, older ones become text."""
    seen = [False]
    def walk(parts):
        if not isinstance(parts, list): return
        for i in range(len(parts) - 1, -1, -1):
            p = parts[i]
            if not isinstance(p, dict): continue
            if p.get('type') in ('image_url', 'image', 'input_image'):
                if seen[0]: parts[i] = {'type': 'text', 'text': '[image omitted]'}
                seen[0] = True
            elif isinstance(p.get('content'), list):  # Anthropic tool_result
                walk(p['content'])
    for m in reversed(msgs):
        if isinstance(m, dict): walk(m.get('content'))


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a): pass

    def fwd(self, method):
        if KEY and self.path != "/health":
            a = self.headers.get("Authorization", "")
            if a != f"Bearer {KEY}" and self.headers.get("x-api-key", "") != KEY:
                data = b'{"error":{"message":"invalid api key","type":"authentication_error"}}'
                self.send_response(401); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
        n = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(n) if n else None
        stream = False
        if body:
            try:
                o = json.loads(body)
                o['model'] = NAME
                if isinstance(o.get('messages'), list): keep_last_image(o['messages'])
                stream = bool(o.get('stream'))
                body = json.dumps(o).encode()
            except Exception:
                pass
        req = urllib.request.Request(f'http://{UP}{self.path}', data=body, method=method, headers={'Content-Type': 'application/json'})
        try:
            r = urllib.request.urlopen(req, timeout=3600); code = r.status
        except urllib.error.HTTPError as e:
            r, code = e, e.code
        except Exception as e:
            data = json.dumps({'error': {'message': repr(e)}}).encode()
            self.send_response(502); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data); return
        if stream and code == 200:
            self.send_response(code)
            self.send_header('Content-Type', 'text/event-stream'); self.send_header('Transfer-Encoding', 'chunked'); self.end_headers()
            buf = b''
            while True:
                c = r.read1(65536)
                if not c: break
                buf += c
                if b'\n' not in buf: continue
                c, _, buf = buf.rpartition(b'\n'); c += b'\n'
                # same field name as llama-server for streamed thinking
                c = c.replace(b'"delta":{"reasoning":', b'"delta":{"reasoning_content":')
                self.wfile.write(b'%x\r\n%s\r\n' % (len(c), c)); self.wfile.flush()
            if buf: self.wfile.write(b'%x\r\n%s\r\n' % (len(buf), buf)); self.wfile.flush()
            self.wfile.write(b'0\r\n\r\n'); return
        data = r.read()
        if code == 200 and self.path.endswith('/chat/completions'):
            try:
                o = json.loads(data)
                for ch in o.get('choices', []):
                    m = ch.get('message') or {}
                    if m.get('reasoning') and not m.get('reasoning_content'):
                        m['reasoning_content'] = m['reasoning']
                    if FILL and not (m.get('content') or '').strip() and (m.get('reasoning_content') or '').strip() and not m.get('tool_calls'):
                        m['content'] = m['reasoning_content']
                data = json.dumps(o).encode()
            except Exception:
                pass
        self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self): self.fwd('GET')
    def do_POST(self): self.fwd('POST')


ThreadingHTTPServer((HOST, LISTEN), H).serve_forever()
