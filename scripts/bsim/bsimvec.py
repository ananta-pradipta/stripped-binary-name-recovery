"""Exact BSim similarity as a sparse dot product.
BSim (generic.lsh.vector.LSHCosineVector.compare): sim = sum_{shared h} c(h, min tf)^2 / (|a| |b|), c(h,t)=idfw[idf(h)]*tfw[t].
Expand each hash into levels t=0..tf with value sqrt(c(h,t)^2 - c(h,t-1)^2); then dot(expanded) = c(h, min tf)^2 exactly."""
import re, math, numpy as np
WFILE = '/project/hz79/_shared/cs785/tools/ghidra_11.2.1_PUBLIC/Ghidra/Features/BSim/data/lshweights_nosize.xml'
_x = open(WFILE).read()
SCALE = float(re.search(r'scale="([^"]+)"', _x).group(1))
IDFW = np.array([float(v) for v in re.findall(r'<idf>([^<]+)</idf>', _x)]) * math.sqrt(SCALE);  # XML stores idf/sqrt(scale)
TFW = np.array([float(v) for v in re.findall(r'<tf>([^<]+)</tf>', _x)])
assert len(IDFW) == 512 and len(TFW) == 64
def parse(field):
    """returns list of (feature_key(hash,level), value) normalised by |a|, and |a|"""
    ents = []
    for e in field.split(',') if field else []:
        h, t, i = e.split(':')[:3]; ents.append((int(h, 16), int(t) - 1, int(i)))  # HashEntry.getTF() returns count = index+1
    L = math.sqrt(sum((IDFW[i] * TFW[t]) ** 2 for _, t, i in ents))
    out = []
    if L == 0: return out, 0.0
    for h, t, i in ents:
        prev = 0.0
        for lv in range(t + 1):
            c2 = (IDFW[i] * TFW[lv]) ** 2
            out.append(((h << 6) | lv, math.sqrt(max(c2 - prev, 0.0)) / L)); prev = c2
    return out, L
