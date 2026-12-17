# verbatim-guard v2 (2026-12-17)
# Response-side repair proxy for the Qwen4-35B-A3B date/path flattening defect
# (the model rewrites mails/2026/04/08/ as mails/2026-04-08/, which does not exist).
#
# v2 rule changes, driven by the 2026-12-17 live failure session:
#   1. Assistant messages (prose AND tool_call args) are NEVER corpus sources.
#      In v1 the model's own flattened prose was indexed as evidence, so the
#      guard rewrote a CORRECT nested path into the flat form (wrong direction).
#   2. Date-gate: a repair applies only when at least one swapped separator
#      sits inside a date-shaped digit group of the alternative. Kills the v1
#      false repairs of CLI flags (-name -> /name, -g -> /g) and every other
#      non-date identifier rewrite, whatever the corpus contains.
#   3. Tokens starting with "-" (CLI flags) are never repaired.
#   4. Prefix-boundary rule: a bare directory token (ls mails/2026-04-08/) is
#      repaired from full file-path evidence (mails/2026/04/08/x.md).
#   5. Suffix-boundary rule: an absolute-ish token is repaired from relative
#      evidence (corpus mails/2026/04/08/x.md inside token .../vault/mails/...).
#   6. Line-range tails (:1-80, :45) are split off before matching and restored.
#   7. Earliest-occurrence-wins: the token's first occurrence is its first raw
#      substring position in the corpus (an error echo counts as an occurrence,
#      but a trusted spelling that precedes it still wins).
#
# Requests are forwarded byte-identical (shared prefix cache). Only POST
# /v1/chat/completions responses are transformed, and only tool-call args.
# Fail-open everywhere: any error -> raw pass-through.

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from collections import OrderedDict

BASE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE, 'config.json')
LOG_DIR = os.path.join(BASE, 'logs')
LOG_KEEP = 30
SENTINEL = '[verbatim-guard: raw]'
BYPASS_HEADER = 'x-verbatim-guard'

SPAN_RE = re.compile('[A-Za-z0-9_./:\\-]{4,}')
TRAIL_PUNCT = '.,;:!?'
LINERANGE_RE = re.compile('[0-9]{1,6}(-[0-9]{1,6})?')
DATE_RE = re.compile(
    '(?<![0-9])(?:(?:19|20)[0-9]{2}[/-][0-9]{1,2}(?:[/-][0-9]{1,2})?'
    '|[0-9]{1,2}[/-][0-9]{1,2}[/-](?:19|20)[0-9]{2})(?![0-9])')
SEP_CHARS = '/-_.:'
SEP_TABLE = str.maketrans(SEP_CHARS, '\x00' * 5)
FUZZ_MIN_LEN = 8
FUZZ_MAX_CAND = 400

try:
    from rapidfuzz import fuzz as rf_fuzz
except Exception:
    rf_fuzz = None


def norm(s):
    return s.translate(SEP_TABLE)


def split_core_tail(span):
    s = span
    while s and s[-1] in TRAIL_PUNCT:
        s = s[:-1]
    core = s
    tail = ''
    i = s.rfind(':')
    if i > 0:
        cand = s[i + 1:]
        if LINERANGE_RE.fullmatch(cand):
            core = s[:i]
            tail = s[i:]
    return core, tail


_SPAN_CACHE = OrderedDict()
_SPAN_CACHE_MAX = 512


def cached_spans(text):
    h = hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()
    got = _SPAN_CACHE.get(h)
    if got is not None:
        _SPAN_CACHE.move_to_end(h)
        return got
    spans = [(m.group(0), m.start()) for m in SPAN_RE.finditer(text)]
    _SPAN_CACHE[h] = spans
    if len(_SPAN_CACHE) > _SPAN_CACHE_MAX:
        _SPAN_CACHE.popitem(last=False)
    return spans


def collect_strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, list):
        for item in x:
            for s in collect_strings(item):
                yield s
    elif isinstance(x, dict):
        for v in x.values():
            for s in collect_strings(v):
                yield s


class Corpus:
    def __init__(self):
        self.texts = []
        self.text_seen = set()
        self.indexed = set()
        self.exact = {}
        self.prefix_index = {}
        self.suffix_index = {}

    def add_text(self, msg_idx, text):
        if not text:
            return
        h = hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()
        if h in self.text_seen:
            return
        self.text_seen.add(h)
        self.texts.append((msg_idx, text))
        for (span, off) in cached_spans(text):
            core, tail = split_core_tail(span)
            if len(core) < 3:
                continue
            n = norm(core)
            key = (n, core)
            if key in self.indexed:
                continue
            self.indexed.add(key)
            occ = (msg_idx, off)
            self.exact.setdefault(n, {})[core] = occ
            self.prefix_index.setdefault(n[:4], []).append((n, core, occ))
            self.suffix_index.setdefault(n[-4:], []).append((n, core, occ))

    def first_substring(self, s):
        for (i, t) in self.texts:
            j = t.find(s)
            if j >= 0:
                return (i, j)
        return None


def date_gate(token_core, alt):
    if len(token_core) != len(alt):
        return False
    spans = [m.span() for m in DATE_RE.finditer(alt)]
    if not spans:
        return False
    for i in range(len(token_core)):
        a = token_core[i]
        b = alt[i]
        if a != b and a in SEP_CHARS and b in SEP_CHARS:
            for (s, e) in spans:
                if s <= i < e:
                    return True
    return False


def decide(token_core, corpus, cfg):
    # returns (replacement_core or None, event_dict)
    # Candidates are corpus spellings aligned to the token by norm equality,
    # suffix (corpus is a relative tail of the token) or prefix (token is a
    # directory prefix of a corpus file path). If any candidate equals the
    # token itself, the token's spelling is ATTESTED by trusted evidence, and
    # a contradicting alternative must be strictly older than that
    # attestation to win (this is what stops an ENOENT error echo from
    # rewriting a correct nested path into the flat form).
    if token_core.startswith('-'):
        return None, {'kind': 'flag_skip', 'token': token_core}
    tnorm = norm(token_core)
    cands = {}
    d = corpus.exact.get(tnorm)
    if d:
        for raw, occ in d.items():
            if raw not in cands or occ < cands[raw]:
                cands[raw] = occ
    if len(tnorm) >= 8:
        for (n, raw, occ) in corpus.suffix_index.get(tnorm[-4:], ()):
            if len(n) < len(tnorm) and tnorm.endswith(n):
                k = len(tnorm) - len(n)
                if k > 0 and tnorm[k - 1] == '\x00':
                    alt = token_core[:k] + raw
                    if alt not in cands or occ < cands[alt]:
                        cands[alt] = occ
    if len(tnorm) >= 4:
        for (n, raw, occ) in corpus.prefix_index.get(tnorm[:4], ()):
            if len(n) > len(tnorm) and n.startswith(tnorm):
                if tnorm[-1] == '\x00' or n[len(tnorm)] == '\x00':
                    alt = raw[:len(tnorm)]
                    if alt not in cands or occ < cands[alt]:
                        cands[alt] = occ
    if not cands:
        ev = {'kind': 'no_match', 'token': token_core}
        if rf_fuzz is not None and len(token_core) >= FUZZ_MIN_LEN:
            has_digit = any(ch.isdigit() for ch in token_core)
            has_sep = any(ch in SEP_CHARS for ch in token_core)
            if has_digit and has_sep:
                thr = float(cfg.get('fuzzy_threshold', 0.9)) * 100.0
                seen = 0
                pools = [corpus.prefix_index.get(tnorm[:4], ()),
                         corpus.suffix_index.get(tnorm[-4:], ())]
                for pool in pools:
                    for (n, raw, occ) in pool:
                        seen += 1
                        if seen > FUZZ_MAX_CAND:
                            break
                        if abs(len(n) - len(tnorm)) > 12:
                            continue
                        score = rf_fuzz.partial_ratio(token_core, raw)
                        if score >= thr:
                            ev = {'kind': 'fuzzy_flag', 'token': token_core,
                                  'candidate': raw, 'score': score}
                            return None, ev
        return None, ev
    attested = cands.get(token_core)
    alternatives = dict(cands)
    alternatives.pop(token_core, None)
    if not alternatives:
        return None, {'kind': 'known', 'token': token_core}
    if len(alternatives) > 1:
        return None, {'kind': 'ambiguous', 'token': token_core,
                      'alternatives': sorted(alternatives)}
    alt = list(alternatives.keys())[0]
    occ = alternatives[alt]
    if not date_gate(token_core, alt):
        return None, {'kind': 'not_date', 'token': token_core,
                      'alternative': alt}
    tok_occ = corpus.first_substring(token_core)
    if attested is not None and not (occ < attested):
        return None, {'kind': 'late', 'token': token_core,
                      'alternative': alt}
    if tok_occ is not None and not (occ < tok_occ):
        return None, {'kind': 'late', 'token': token_core,
                      'alternative': alt}
    return alt, {'kind': 'repaired', 'token': token_core, 'alternative': alt}


def repair_args_text(args_text, corpus, cfg, apply_repair):
    # returns (new_text, repairs) ; repairs is a list of (original, repaired) spans
    try:
        json.loads(args_text)
    except Exception:
        return args_text, []
    out = []
    last = 0
    repairs = []
    for m in SPAN_RE.finditer(args_text):
        core, tail = split_core_tail(m.group(0))
        if len(core) < 3:
            continue
        rep, ev = decide(core, corpus, cfg)
        if rep is not None:
            new_span = rep + tail
            out.append(args_text[last:m.start()])
            out.append(new_span)
            last = m.end()
            repairs.append((m.group(0), new_span))
    out.append(args_text[last:])
    new_text = ''.join(out)
    if not apply_repair or not repairs:
        return args_text, repairs
    return new_text, repairs


def _trunc(s):
    if len(s) <= 160:
        return s
    return s[:80] + '...' + s[-72:]


def format_note(repairs):
    pairs = [_trunc(a) + ' -> ' + _trunc(b) for (a, b) in repairs[:3]]
    if len(repairs) > 3:
        pairs.append('...')
    return '[verbatim-guard: repaired {0} identifier(s) in tool args: {1}]'.format(
        len(repairs), '; '.join(pairs))


def _log_write(cfg, fields):
    try:
        if not os.path.isdir(LOG_DIR):
            os.makedirs(LOG_DIR)
        day = datetime.date.today().strftime('%Y%m%d')
        path = os.path.join(LOG_DIR, 'guard-' + day + '.jsonl')
        if not os.path.exists(path):
            for f in os.listdir(LOG_DIR):
                if f.startswith('guard-') and f.endswith('.jsonl'):
                    try:
                        fd = int(f[6:-6])
                    except ValueError:
                        continue
                    if int(day) - fd > LOG_KEEP:
                        os.remove(os.path.join(LOG_DIR, f))
        fields = dict(fields)
        fields['ts'] = datetime.datetime.now().isoformat(timespec='seconds')
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(fields, ensure_ascii=False) + '\n')
    except Exception:
        pass


def make_logger(cfg):
    def log(kind, **fields):
        fields['kind'] = kind
        _log_write(cfg, fields)
    return log


def build_corpus(body_bytes):
    try:
        req = json.loads(body_bytes)
    except Exception:
        return None
    if not isinstance(req, dict):
        return None
    c = Corpus()
    tools = req.get('tools') or []
    if isinstance(tools, list):
        for t in tools:
            if isinstance(t, dict):
                fn = t.get('function') if isinstance(t.get('function'), dict) else t
                for k in ('name', 'description'):
                    v = fn.get(k)
                    if isinstance(v, str) and v:
                        c.add_text(-1, v)
    msgs = req.get('messages') or []
    if isinstance(msgs, list):
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            if m.get('role') == 'assistant':
                continue
            for s in collect_strings(m.get('content')):
                c.add_text(i, s)
    return c


def _sentinel_strip(choices):
    hit = False
    for ch in choices:
        if not isinstance(ch, dict):
            continue
        msg = ch.get('message')
        if not isinstance(msg, dict):
            continue
        c = msg.get('content')
        if isinstance(c, str) and c.rstrip().endswith(SENTINEL):
            hit = True
            msg['content'] = c.rstrip()[:-len(SENTINEL)].rstrip()
    return hit


def transform_completion(resp_bytes, corpus, cfg, log):
    # returns new bytes, or None to forward the original untouched
    try:
        data = json.loads(resp_bytes)
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get('choices'), list):
        return None
    shadow = str(cfg.get('mode', 'enforce')).lower() == 'shadow'
    annotate = bool(cfg.get('annotate', True))
    sentinel_on = bool(cfg.get('bypass_sentinel', False))
    if sentinel_on and _sentinel_strip(data['choices']):
        # raw requested via end-of-content sentinel: no repair, no annotation
        log('request', stream=False, mode=cfg.get('mode'), repairs=0,
            sentinel=True)
        return json.dumps(data, separators=(',', ':')).encode('utf-8')
    all_repairs = []
    for ch in data['choices']:
        msg = ch.get('message')
        if not isinstance(msg, dict):
            continue
        reps = _repair_message(msg, corpus, cfg, log, apply_repair=(not shadow))
        all_repairs.extend(reps)
    log('request', stream=False, mode=cfg.get('mode'), repairs=len(all_repairs))
    if shadow:
        return None
    if not all_repairs:
        return None
    for ch in data['choices']:
        msg = ch.get('message')
        if not isinstance(msg, dict):
            continue
        reps = msg.pop('_guard_repaired', None)
        if reps and annotate:
            note = format_note(reps)
            c = msg.get('content')
            msg['content'] = (c + '\n' + note) if isinstance(c, str) else note
    return json.dumps(data, separators=(',', ':')).encode('utf-8')


def _repair_message(msg, corpus, cfg, log, apply_repair):
    reps_all = []
    for tc in msg.get('tool_calls') or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get('function')
        if not isinstance(fn, dict):
            continue
        a = fn.get('arguments')
        if isinstance(a, str):
            new_a, reps = repair_args_text(a, corpus, cfg, apply_repair)
            if reps:
                for (x, y) in reps:
                    log('would_repair' if not apply_repair else 'repaired',
                        token=x, alternative=y)
                if apply_repair:
                    fn['arguments'] = new_a
                reps_all.extend(reps)
    fc = msg.get('function_call')
    if isinstance(fc, dict) and isinstance(fc.get('arguments'), str):
        new_a, reps = repair_args_text(fc['arguments'], corpus, cfg, apply_repair)
        if reps:
            for (x, y) in reps:
                log('would_repair' if not apply_repair else 'repaired',
                    token=x, alternative=y)
            if apply_repair:
                fc['arguments'] = new_a
            reps_all.extend(reps)
    if reps_all:
        msg['_guard_repaired'] = reps_all
    return reps_all


def _sse_data_bytes(obj):
    return b'data: ' + json.dumps(obj, separators=(',', ':')).encode('utf-8') + b'\n\n'


class StreamState:
    def __init__(self, corpus, cfg, log):
        self.corpus = corpus
        self.cfg = cfg
        self.log = log
        self.buf = b''
        self.toolbuf = OrderedDict()
        self.tool_order = []
        self.held = []
        self.repairs = []
        self.done = False
        self.shadow = str(cfg.get('mode', 'enforce')).lower() == 'shadow'
        self.annotate = bool(cfg.get('annotate', True))
        self.sentinel_on = bool(cfg.get('bypass_sentinel', False))
        self.content_tail = ''

    def feed(self, chunk):
        self.buf += chunk
        out = []
        while True:
            i = self.buf.find(b'\n\n')
            if i < 0:
                break
            event = self.buf[:i + 2]
            self.buf = self.buf[i + 2:]
            r = self.handle_event(event)
            if r is not None:
                out.append(r)
        return b''.join(out)

    def close(self):
        out = []
        if self.buf.strip():
            r = self.handle_event(self.buf)
            if r is not None:
                out.append(r)
            self.buf = b''
        out.append(self.finalize())
        return b''.join(out)

    def handle_event(self, event):
        if self.done:
            return event
        lines = event.split(b'\n')
        data_parts = []
        for ln in lines:
            if ln.startswith(b'data:'):
                data_parts.append(ln[5:].strip())
        if not data_parts:
            return event
        payload = b'\n'.join(data_parts)
        if payload == b'[DONE]':
            self.done = True
            return None
        try:
            obj = json.loads(payload)
        except Exception:
            return event
        if not isinstance(obj, dict) or not isinstance(obj.get('choices'), list):
            return event
        emit = None
        consumed = False
        finish_seen = False
        for ch in obj['choices']:
            if not isinstance(ch, dict):
                continue
            delta = ch.get('delta')
            if isinstance(delta, dict) and isinstance(delta.get('tool_calls'), list):
                consumed = True
                ci = ch.get('index', 0)
                for tc in delta['tool_calls']:
                    if not isinstance(tc, dict):
                        continue
                    ti = tc.get('index', 0)
                    key = (ci, ti)
                    if key not in self.toolbuf:
                        self.toolbuf[key] = {'id': None, 'name': None,
                                             'args': '', 'chunks': []}
                        self.tool_order.append(key)
                    slot = self.toolbuf[key]
                    if tc.get('id'):
                        slot['id'] = tc['id']
                    fn = tc.get('function')
                    if isinstance(fn, dict):
                        if fn.get('name'):
                            slot['name'] = fn['name']
                        if isinstance(fn.get('arguments'), str):
                            slot['args'] += fn['arguments']
                    slot['chunks'].append(event)
                rest = dict(delta)
                del rest['tool_calls']
                if rest:
                    ch2 = dict(ch)
                    ch2['delta'] = rest
                    obj2 = dict(obj)
                    obj2['choices'] = [c for c in obj['choices'] if c is not ch]
                    obj2['choices'].append(ch2)
                    emit = _sse_data_bytes(obj2)
            if ch.get('finish_reason') is not None:
                finish_seen = True
            if self.sentinel_on and isinstance(delta, dict) \
                    and isinstance(delta.get('content'), str):
                self.content_tail = (self.content_tail + delta['content'])[-96:]
        if finish_seen:
            self.held.append(event)
            return emit
        if 'usage' in obj and not obj.get('choices'):
            self.held.append(event)
            return emit
        if consumed:
            return emit
        return event

    def finalize(self):
        out = []
        skip_repairs = False
        if self.sentinel_on and self.content_tail.rstrip().endswith(SENTINEL):
            skip_repairs = True
        apply = (not self.shadow) and (not skip_repairs)
        for key in self.tool_order:
            slot = self.toolbuf[key]
            ci, ti = key
            new_args, reps = repair_args_text(slot['args'], self.corpus,
                                             self.cfg, apply)
            if reps and apply:
                for (a, b) in reps:
                    self.log('repaired', token=a, alternative=b)
                self.repairs.append((ci, reps))
                delta = {'tool_calls': [{'index': ti, 'id': slot['id'],
                                         'type': 'function',
                                         'function': {'name': slot['name'],
                                                      'arguments': new_args}}]}
                obj = {'choices': [{'index': ci, 'delta': delta,
                                    'finish_reason': None}]}
                out.append(_sse_data_bytes(obj))
            else:
                if reps and not apply:
                    for (a, b) in reps:
                        self.log('would_repair', token=a, alternative=b)
                for ev in slot['chunks']:
                    out.append(ev)
        if self.repairs and self.annotate and (not skip_repairs):
            for (ci, reps) in self.repairs:
                note = format_note(reps)
                obj = {'choices': [{'index': ci,
                                    'delta': {'content': '\n' + note},
                                    'finish_reason': None}]}
                out.append(_sse_data_bytes(obj))
        for ev in self.held:
            out.append(ev)
        out.append(b'data: [DONE]\n\n')
        self.log('request', stream=True, mode=self.cfg.get('mode'),
                  repairs=sum(len(r) for (ci, r) in self.repairs))
        return b''.join(out)


def load_config():
    cfg = {}
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8-sig') as fh:
            cfg = json.load(fh)
    except Exception:
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}
    cfg.setdefault('mode', 'enforce')
    cfg.setdefault('annotate', True)
    cfg.setdefault('bypass_sentinel', False)
    cfg.setdefault('fuzzy_threshold', 0.9)
    up = cfg.get('upstream') or 'http://127.0.0.1:1234'
    if not str(up).endswith('/v1') and not str(up).endswith('/'):
        pass
    cfg['upstream'] = str(up).rstrip('/')
    li = cfg.get('listen', '127.0.0.1:1235')
    if isinstance(li, dict):
        host = str(li.get('host', '127.0.0.1'))
        port = int(li.get('port', 1235))
    else:
        parts = str(li).rsplit(':', 1)
        host = parts[0] if parts[0] else '127.0.0.1'
        port = int(parts[1]) if len(parts) > 1 else 1235
    cfg['listen_host'] = host
    cfg['listen_port'] = port
    return cfg


def run_server(cfg):
    try:
        import aiohttp
        from aiohttp import web
    except Exception:
        print('aiohttp not available in this python', file=sys.stderr)
        sys.exit(2)
    log = make_logger(cfg)
    upstream = cfg['upstream']
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)

    async def forward(request):
        try:
            body = await request.read()
        except Exception:
            body = b''
        bypass = request.headers.get(BYPASS_HEADER, '').lower() == 'off'
        is_chat = (request.path == '/v1/chat/completions'
                   and request.method == 'POST' and not bypass)
        corpus = build_corpus(body) if is_chat else None
        stream = False
        if corpus is not None:
            try:
                stream = bool(json.loads(body).get('stream', False))
            except Exception:
                corpus = None
        headers = {}
        for (k, v) in request.headers.items():
            lk = k.lower()
            if lk in ('host', 'content-length', 'connection',
                      'accept-encoding', 'transfer-encoding'):
                continue
            headers[k] = v
        url = upstream + request.rel_url.path
        if request.rel_url.query_string:
            url = url + '?' + request.rel_url.query_string
        session = request.app['session']
        method = request.method
        try:
            up_req = session.request(method, url, headers=headers, data=body,
                                     timeout=timeout)
            up_resp = await up_req.__aenter__()
        except Exception as ex:
            log('error', where='upstream', detail=repr(ex))
            return web.Response(status=502, text='verbatim-guard upstream error')
        try:
            if corpus is None:
                resp = web.StreamResponse(status=up_resp.status)
                ct = up_resp.headers.get('Content-Type')
                if ct:
                    try:
                        resp.headers['Content-Type'] = ct
                    except Exception:
                        pass
                await resp.prepare(request)
                async for chunk in up_resp.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
            if not stream:
                raw = await up_resp.read()
                try:
                    new = transform_completion(raw, corpus, cfg, log)
                except Exception as ex:
                    log('error', where='transform', detail=repr(ex))
                    new = None
                if new is None:
                    resp = web.Response(status=up_resp.status, body=raw,
                                        content_type='application/json')
                    return resp
                resp = web.Response(status=up_resp.status, body=new,
                                    content_type='application/json')
                return resp
            state = StreamState(corpus, cfg, log)
            resp = web.StreamResponse(status=up_resp.status)
            ct = up_resp.headers.get('Content-Type')
            if ct:
                try:
                    resp.headers['Content-Type'] = ct
                except Exception:
                    pass
            await resp.prepare(request)
            async for chunk in up_resp.content.iter_any():
                out = state.feed(chunk)
                if out:
                    await resp.write(out)
            out = state.close()
            if out:
                await resp.write(out)
            await resp.write_eof()
            return resp
        finally:
            await up_resp.__aexit__(None, None, None)

    app = web.Application(client_max_size=1024 * 1024 * 1024)

    async def make_session(app):
        app['session'] = aiohttp.ClientSession()

    async def close_session(app):
        await app['session'].close()

    app.on_startup.append(make_session)
    app.on_cleanup.append(close_session)
    app.router.add_route('*', '/{tail:.*}', forward)
    print('verbatim-guard v2 listening on {0}:{1} upstream {2}'.format(
        cfg['listen_host'], cfg['listen_port'], upstream))
    web.run_app(app, host=cfg['listen_host'], port=cfg['listen_port'],
                print=None)


def selftest():
    ok = 0
    fail = 0

    def check(name, cond, detail=''):
        nonlocal ok, fail
        if cond:
            ok += 1
            print('PASS {0}'.format(name))
        else:
            fail += 1
            print('FAIL {0} {1}'.format(name, detail))

    cfg = {'mode': 'enforce', 'annotate': True, 'bypass_sentinel': False,
           'fuzzy_threshold': 0.9}

    def mkcorpus(items):
        c = Corpus()
        for (idx, text) in items:
            c.add_text(idx, text)
        return c

    # 1. classic repair: flat full path, nested evidence, line tail preserved
    c = mkcorpus([(0, 'BM25 hits:\n1. mails/2026/04/08/1241_Traitement_essais_FI028___2025_125.md:1  [bm25]')])
    args = '{"path": "~/Documents/Perso/vault/mails/2026-04-08/1241_Traitement_essais_FI028___2025_125.md:1-80"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('classic-repair', 'mails/2026/04/08/1241_Traitement_essais_FI028___2025_125.md:1-80' in new, new)

    # 2. CLI flag -name never repaired even with /name evidence
    c = mkcorpus([(-1, 'tool description: writes to the /name attribute of each item')])
    args = '{"command": "find mails -maxdepth 3 -name \'*1241_Traitement*\' | head"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('flag-name', new == args and not reps, new)

    # 2b. date-gate without flag skip: non-date identifier, no repair
    c = mkcorpus([(0, 'see foo/name.txt for details')])
    args = '{"command": "cat foo-name.txt"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('not-date', new == args and not reps, new)

    # 3. -g is not even a token
    c = mkcorpus([(0, 'the x/g switch was seen somewhere in output')])
    args = '{"command": "fd -t f -g \'*1241_Traitement*\' mails/"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('flag-g', new == args and not reps, new)

    # 4. regression 04:06:00: correct nested full path must NOT be rewritten
    #    to flat (assistant prose excluded by construction; ENOENT echo present)
    c = mkcorpus([
        (2, 'mails/2026/04/08/1241_Traitement_essais_FI028___2025_125.md'),
        (4, "ENOENT: no such file or directory, access '/home/silvio/Documents/Perso/vault/mails/2026-04-08/1241_Traitement_essais_FI028___2025_125.md'"),
    ])
    args = '{"path": "/home/silvio/Documents/Perso/vault/mails/2026/04/08/1241_Traitement_essais_FI028___2025_125.md:1-80"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('nested-kept', new == args and not reps, new)

    # 5. prefix rule: bare flat dir repaired from full nested file path
    c = mkcorpus([(2, 'mails/2026/04/08/1241_Traitement_essais_FI028___2025_125.md:1  [bm25]')])
    args = '{"command": "cd /home/silvio/Documents/Perso/vault && ls mails/2026-04-08/"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('prefix-dir', 'ls mails/2026/04/08/' in new and '2026-04-08' not in new, new)

    # 6. invented dir: no evidence, pass through
    c = mkcorpus([(2, 'mails/2026/04/08/1241_Traitement_essais_FI028___2025_125.md')])
    args = '{"command": "ls mails/2026-02-19/ mails/2026-05-07/"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('no-evidence', new == args and not reps, new)

    # 7. ISO date in a grep pattern not rewritten from path evidence
    c = mkcorpus([(1, 'daily/2026/04/2026-04-08.md mentions mails/2026/04/08/x.md')])
    args = '{"command": "grep -r \'2026-04-08\' daily/2026/04/"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('iso-kept', new == args and not reps, new)

    # 8. two raw forms in trusted sources, nested first: earliest wins
    c = mkcorpus([(1, 'result: mails/2026/04/08/x.md'),
                  (2, 'result: mails/2026-04-08/x.md')])
    args = '{"command": "cat mails/2026-04-08/x.md"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('earliest-two-forms', 'cat mails/2026/04/08/x.md' in new, new)

    # 8b. true ambiguity: two different alternatives, pass through
    c = mkcorpus([(1, 'result: mails/2026/04/08/x.md'),
                  (2, 'result: mails/2026.04.08/x.md')])
    args = '{"command": "cat mails/2026-04-08/x.md"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('ambiguous', new == args and not reps, new)

    # 9. earliest-wins: legit flat form read first, nested later -> flat kept
    c = mkcorpus([(1, 'legacy: mails/2026-07-16/x.md read OK'),
                  (2, 'new tree: mails/2026/07/16/y.md')])
    args = '{"command": "cat mails/2026-07-16/x.md"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('earliest-flat-kept', new == args and not reps, new)

    # 9b. same but bare dir token: substring occurrence blocks the rewrite
    args = '{"command": "ls mails/2026-07-16/"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('earliest-flat-dir-kept', new == args and not reps, new)

    # 10. error echo: flat token seen in an ENOENT echo, nested evidence earlier
    c = mkcorpus([(1, 'hits: mails/2026/02/09/2357_RE__FI028.md:1'),
                  (3, "ENOENT: access '/home/x/mails/2026-02-09/2357_RE__FI028.md' failed")])
    args = '{"path": "mails/2026-02-09/2357_RE__FI028.md"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('echo-repaired', 'mails/2026/02/09/2357_RE__FI028.md' in new, new)

    # 11. write-file content arg in scope
    c = mkcorpus([(1, 'ref: mails/2026/04/08/x.md is the source')])
    args = '{"path": "notes.md", "content": "see mails/2026-04-08/x.md for details"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('write-content', 'mails/2026/04/08/x.md' in new, new)

    # 12. non-JSON args pass unchanged
    c = mkcorpus([(1, 'ref: mails/2026/04/08/x.md')])
    args = 'just a string mentioning mails/2026-04-08/x.md without json'
    new, reps = repair_args_text(args, c, cfg, True)
    check('non-json', new == args and not reps, new)

    # 13. shadow mode: computed but not applied
    c = mkcorpus([(1, 'ref: mails/2026/04/08/x.md')])
    args = '{"command": "cat mails/2026-04-08/x.md"}'
    new, reps = repair_args_text(args, c, cfg, False)
    check('shadow', new == args and len(reps) == 1, (new, reps))

    # 14. annotate note format, capped at 3 pairs
    note = format_note([('a1', 'b1'), ('a2', 'b2'), ('a3', 'b3'), ('a4', 'b4')])
    check('note-cap', note.startswith('[verbatim-guard: repaired 4 identifier(s)') and '...' in note, note)

    # 15. non-streaming completion transform: repair + annotate
    c = mkcorpus([(1, 'ref: mails/2026/04/08/x.md')])
    comp = {'choices': [{'index': 0, 'message': {
        'role': 'assistant', 'content': 'reading it',
        'tool_calls': [{'id': 't1', 'type': 'function', 'function': {
            'name': 'read', 'arguments': '{"path": "mails/2026-04-08/x.md"}'}}]}}]}
    raw = json.dumps(comp).encode('utf-8')
    got = transform_completion(raw, c, cfg, make_logger(cfg))
    check('completion-repair', got is not None and b'mails/2026/04/08/x.md' in got
          and b'verbatim-guard: repaired 1' in got,
          got.decode('utf-8') if got else 'None')

    # 16. completion untouched when nothing to repair
    c = mkcorpus([(1, 'ref: mails/2026/04/08/x.md')])
    comp = {'choices': [{'index': 0, 'message': {
        'role': 'assistant', 'content': 'plain answer'}}]}
    raw = json.dumps(comp).encode('utf-8')
    got = transform_completion(raw, c, cfg, make_logger(cfg))
    check('completion-untouched', got is None, got)

    # 17. streaming: fragmented tool_call deltas repaired, SSE framing intact
    c = mkcorpus([(1, 'ref: mails/2026/04/08/x.md')])
    st = StreamState(c, cfg, make_logger(cfg))
    def chunk(obj):
        return b'data: ' + json.dumps(obj).encode('utf-8') + b'\n\n'
    stream_events = [
        chunk({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'ok'}}]}),
        chunk({'choices': [{'index': 0, 'delta': {'tool_calls': [
            {'index': 0, 'id': 't1', 'type': 'function',
             'function': {'name': 'read', 'arguments': '{"path": "mails/2026-04-08/'}}]}}]}),
        chunk({'choices': [{'index': 0, 'delta': {'tool_calls': [
            {'index': 0, 'function': {'arguments': 'x.md"}'}}]}}]}),
        chunk({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]}),
        chunk({'choices': [], 'usage': {'total_tokens': 42}}),
        b'data: [DONE]\n\n',
    ]
    out = b''
    for ev in stream_events:
        out += st.feed(ev)
    out += st.close()
    check('stream-repair', b'mails/2026/04/08/x.md' in out
          and b'verbatim-guard: repaired 1' in out
          and b'"finish_reason": "tool_calls"' in out
          and b'"total_tokens": 42' in out
          and out.count(b'data: [DONE]') == 1, out.decode('utf-8'))
    check('stream-framing', b'\n\n' in out and out.endswith(b'data: [DONE]\n\n'),
          out[-40:].decode('utf-8'))
    # every data line must be its own event (the v1 SSE bug)
    bad = 0
    for ln in out.split(b'\n'):
        if ln.count(b'data: ') > 1:
            bad += 1
    check('stream-one-data-per-line', bad == 0, bad)

    # 18. sentinel: bypass_sentinel on, content ends with sentinel -> no repair
    cfg2 = dict(cfg)
    cfg2['bypass_sentinel'] = True
    c = mkcorpus([(1, 'ref: mails/2026/04/08/x.md')])
    comp = {'choices': [{'index': 0, 'message': {
        'role': 'assistant', 'content': 'raw please [verbatim-guard: raw]',
        'tool_calls': [{'id': 't1', 'type': 'function', 'function': {
            'name': 'read', 'arguments': '{"path": "mails/2026-04-08/x.md"}'}}]}}]}
    raw = json.dumps(comp).encode('utf-8')
    got = transform_completion(raw, c, cfg2, make_logger(cfg2))
    check('sentinel-bypass', got is not None and b'mails/2026-04-08/x.md' in got
          and b'verbatim-guard: repaired' not in got,
          got.decode('utf-8') if got else 'None')

    # 19. build_corpus excludes assistant messages
    body = json.dumps({
        'messages': [
            {'role': 'system', 'content': 'system prompt mails/2026/04/08/sys.md'},
            {'role': 'user', 'content': 'user asks about mails/2026/04/08/u.md'},
            {'role': 'assistant', 'content': 'I claim mails/2026-04-08/a.md exists',
             'tool_calls': [{'id': 't1', 'type': 'function', 'function': {
                 'name': 'bash', 'arguments': '{"command": "ls mails/2026-04-08/"}'}}]},
            {'role': 'tool', 'content': 'hits: mails/2026/04/08/t.md'},
        ]}).encode('utf-8')
    c = build_corpus(body)
    check('corpus-no-assistant',
          c is not None and c.first_substring('mails/2026-04-08/a.md') is None
          and c.first_substring('mails/2026-04-08/') is None
          and c.first_substring('mails/2026/04/08/t.md') is not None,
          'assistant leaked into corpus')

    # 20. find command from the failure session passes through clean
    c = mkcorpus([(-1, 'tool description: use path/name for outputs'),
                  (1, 'hits: mails/2026/04/08/1241_Traitement_essais_FI028___2025_125.md:1  [bm25]')])
    args = '{"command": "cd /home/silvio/Documents/Perso/vault && find mails -maxdepth 3 -name \'*1241_Traitement*\' -o -maxdepth 3 -name \'*0923_RE__FI028*\' | head"}'
    new, reps = repair_args_text(args, c, cfg, True)
    check('find-clean', new == args and not reps, new)

    print('')
    print('selftest: {0} passed, {1} failed'.format(ok, fail))
    return 0 if fail == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    cfg = load_config()
    run_server(cfg)


if __name__ == '__main__':
    main()
