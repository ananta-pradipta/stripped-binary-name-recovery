"""Verbatim scorer helpers from scripts/ctx_checks/baseline_fn_dump.py (canon + prf)."""
import re, subprocess, collections
def my_split(name):
    n = name.replace(' ', '').strip('_.'); n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n); n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]
def prf(pred, true):
    p, t = my_split(pred) if pred else [], my_split(true)
    if not p and not t: return 1.0
    if not p or not t: return 0.0
    pc, tc = collections.Counter(p), collections.Counter(t); tp = sum(min(pc[k], tc[k]) for k in pc)
    if not tp: return 0.0
    pr, rc = tp / len(p), tp / len(t); return 2 * pr * rc / (pr + rc)
_D = {}
def demangle(names):
    todo = sorted({n for n in names if n and n.startswith('_Z') and n not in _D})
    for i in range(0, len(todo), 5000):
        ch = todo[i:i + 5000]; r = subprocess.run(['c++filt'], input='\n'.join(ch), capture_output=True, text=True); _D.update(dict(zip(ch, r.stdout.splitlines())))
def canon(n):
    n = _D.get(n, n); n = re.sub(r'\(.*\)$', '', n); n = re.sub(r'<[^<>]*>', '', n); n = re.sub(r'<[^<>]*>', '', n)
    parts = n.split('::')[-2:] if '::' in n else [n]; return '_'.join(p for p in parts if p)
