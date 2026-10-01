#!/usr/bin/env python3
"""Systematic error taxonomy for HyDRA (caller/callee system) on the LineageBench test tier.
Error = routed prediction is not an exact canonical match. Rule-based categories, first match wins:
  router   : the head that was NOT selected is exact (wrong head chosen)
  near     : sub-token F1 >= 0.5 (synonym/partial; 'reorder' if same sub-token multiset)
  partial  : 0 < F1 < 0.5
  generic  : F1 = 0 and every predicted sub-token is in a small generic vocabulary (init, get, main, ...)
  no_evid  : F1 = 0 and no ground-truth sub-token (len>=3) occurs in the truncated model input
  missed   : F1 = 0 although >= 1 ground-truth sub-token occurs in the input
Inputs: fnrecords_cg.tsv (routing, canonical truth), predictions/lineagebench_{retrieval,generation}_head_preds.tsv,
input_evidence_test.tsv (Wulver job). Outputs: error_taxonomy.json + ERROR_TAXONOMY_SAMPLE.md"""
import csv, json, random, collections, sys, os
sys.path.insert(0, os.path.expanduser('~/cs785-project/scripts/bsim'))
from scorer import my_split, prf
D = os.path.expanduser('~/cs785-project/results/dualhead_v2/final_cg')
GENERIC = set('main usage init fini start run do process handle handler callback cb get set new free create destroy delete alloc open close read write print dump parse check test update reset cleanup clear error err fail die exit func fn helper wrapper internal impl data value info list next find lookup add remove copy compare cmp hash size len str buf'.split())
def load_preds(f):
    return {(r['binary'], r['entry_addr']): r for r in csv.DictReader(open(f'{D}/predictions/{f}'), delimiter='\t') if r['tier'] == 'test'}
R = load_preds('lineagebench_retrieval_head_preds.tsv'); G = load_preds('lineagebench_generation_head_preds.tsv')
EV = {(r['binary'], r['entry_addr']): r for r in csv.DictReader(open(f'{D}/input_evidence_test.tsv'), delimiter='\t')}
rows = [r for r in csv.DictReader(open(f'{D}/fnrecords_cg.tsv'), delimiter='\t') if r['tier'] == 'test']
cnt = collections.Counter(); bycat = collections.defaultdict(collections.Counter); bys = collections.defaultdict(collections.Counter)
samples = collections.defaultdict(list); mism = 0; n = 0; nerr = 0; recs = []
for r in rows:
    k = (r['binary'], r['entry_addr'])
    if k not in R or k not in G or k not in EV: continue
    n += 1; useR = r['use_R'] == '1'
    f1 = float(r['f1_R'] if useR else r['f1_A']); em = int(r['em_R'] if useR else r['em_A'])
    sel, oth = (R[k], G[k]) if useR else (G[k], R[k])
    if abs(float(sel['f1_v2']) - f1) > 1e-3: mism += 1
    if em: continue
    nerr += 1; pred = sel['pred']; true = r['canon_true']; oth_em = int(r['em_A'] if useR else r['em_R'])
    pt, tt = my_split(pred), my_split(true); ev = EV[k]
    if oth_em: c = 'router'
    elif f1 >= 0.5: c = 'near/reorder' if collections.Counter(pt) == collections.Counter(tt) else 'near'
    elif f1 > 0: c = 'partial'
    elif pt and all(t in GENERIC for t in pt): c = 'generic'
    elif int(ev['n_tok']) > 0 and int(ev['n_tok_in_input']) == 0: c = 'no_evidence'
    elif int(ev['n_tok']) == 0: c = 'no_evidence'
    else: c = 'missed_evidence'
    top = c.split('/')[0]
    cnt[top] += 1; bycat[r['category']][top] += 1; bys[r['setting']][top] += 1
    recs.append((top, c, r['package'], r['setting'], r['category'], true, pred, oth['pred'], 'R' if useR else 'G', f1, ev['n_tok_in_input'] + '/' + ev['n_tok']))
random.seed(7)
by = collections.defaultdict(list)
for x in recs: by[x[0]].append(x)
order = ['router', 'near', 'partial', 'generic', 'no_evidence', 'missed_evidence']
pct = lambda c: {k: round(100 * c[k] / sum(c.values()), 1) for k in order}
res = {'test_functions': n, 'errors': nerr, 'f1_consistency_mismatches': mism, 'counts': {k: cnt[k] for k in order}, 'share_pct': pct(cnt),
       'share_by_category_pct': {c: pct(v) for c, v in bycat.items()}, 'share_by_setting_pct': {s: pct(v) for s, v in bys.items()},
       'reorder_within_near': sum(1 for x in recs if x[1] == 'near/reorder'),
       'generic_vocab': sorted(GENERIC)}
json.dump(res, open(f'{D}/error_taxonomy.json', 'w'), indent=1); print(json.dumps({k: res[k] for k in ['test_functions', 'errors', 'f1_consistency_mismatches', 'counts', 'share_pct', 'share_by_setting_pct', 'share_by_category_pct', 'reorder_within_near']}, indent=1))
with open(f'{D}/ERROR_TAXONOMY_SAMPLE.md', 'w') as fh:
    fh.write('# HyDRA error taxonomy: random sample for review\n\nRule-based categories (first match wins). Columns: package, setting (NCT = related-software transfer, FT = far transfer), name category, ground truth, routed prediction, other head\'s prediction, selected head, F1, truth sub-tokens found in input.\n\n')
    for o in order:
        fh.write(f'## {o} ({cnt[o]:,} errors, {res["share_pct"][o]}%)\n\n| pkg | setting | category | truth | prediction | other head | head | F1 | evidence |\n|---|---|---|---|---|---|---|---|---|\n')
        for x in random.sample(by[o], min(20, len(by[o]))):
            fh.write(f'| {x[2]} | {x[3]} | {x[4]} | `{x[5]}` | `{x[6]}` | `{x[7]}` | {x[8]} | {x[9]:.2f} | {x[10]} |\n')
        fh.write('\n')
print('EFFECT: taxonomy over', nerr, 'errors')
