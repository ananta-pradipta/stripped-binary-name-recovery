# Pre-writing audit of the FSE paper numbers (2026-09-28)

Scope: every number in paper v3.1 that comes from the adopted single-backbone system (LineageBench test tier) and the
Punstrip system, recomputed from the raw prediction files with an independent scorer
(`scripts/ctx_checks/audit_paper_numbers.py`, `audit_followup.py`; the HPC cluster jobs 1350802, 1350831; raw JSON in this folder).
Independent = own sub-token splitter and F1, own canonicalisation call, own router and quality-regressor refit on the
validation tier, own kNN top-1 recomputation from the stored embeddings.

## 1. Split integrity — PASS
| check | result |
|---|---|
| package overlap train/val, train/test, val/test | none |
| binary overlap between tiers | 0 |
| duplicate (binary, address) keys in test | 0 |
| test packages by regime | 27 FT / 23 RHT (paper: 27 / 23) |
| val packages by regime | 7 FT / 3 RHT (paper: 3 reuse-heavy by design) |
| protocol filter log | test raw 362,912 → −81,988 body-in-train → −12,746 linker-visible → 268,178 scored |
| sampled ELF check (60 test binaries, 33,426 scored fns) | 0 binaries with `.symtab`; 0 scored functions present in `.dynsym` |
| decompiled-text duplicates test→train (after token-hash dedup) | 1,457 rows (0.54%); F1 0.69 on them vs 0.23 elsewhere; negligible weight |
| decompiled-text duplicates within test | 15.0% of rows repeat within test (other builds of the same package) — motivates package-level F1 |
| Punstrip tiers | 0 shared packages, 0 shared binaries; our train rows ⊂ train manifest (8,834 of 9,042 bins have rows); 33.7% of test names occur in Punstrip train |

**Binary counts:** the paper says 997 train / 611 test binaries. Those are the binaries *assigned* by split_v2; after
deduplication 956 / 610 retain at least one scored function. Fix wording.

## 2. Headline numbers — REPRODUCED (common 268,136 test keys, unified canonical scoring)
| row | paper | audit |
|---|---|---|
| G (generation head) fn / pkg / EM | 0.213 / 0.400 / 5.9% | 0.2125 / 0.4000 / 5.91% |
| R (retrieval head) | 0.138 / 0.419 / 10.2% | 0.1382 / 0.4194 / 10.23% |
| routed (MLP, val-fit) | 0.237 / 0.472 / 10.7% | 0.2355–0.2365 / 0.4698–0.4717 / 10.6% over 5 seeds (mean 0.2360 / 0.4706) |
| oracle | 0.255 / 0.505 | 0.2551 / 0.5051 |
| FT / RHT (routed, pkg) | 0.169 / 0.828 | 0.169 / 0.825 (seed 42) |
| routed − G, routed − R (pkg bootstrap) | +0.072 [0.048, 0.096], +0.052 [0.033, …] | +0.070 [0.047, 0.094], +0.051 [0.030, 0.071] |
| seen-name EM: SymGen vs R | 7% vs 81% | 6.9% vs 81.5% (n = 33,648) |
| callgraph head | 0.214 / 0.403 | 0.2138 / 0.4030 |
| no-context head (Table 7) | 0.184 / 0.360 | **0.1852 / 0.3684** — paper row came from an older scoring run; update |
| SymGen-34B fn / pkg / EM | 0.145 / 0.196 / 2.9% | 0.1445 / **0.194** / 2.9%; FT 0.118 / **0.142**; RHT 0.276 / **0.255** |
| BLens | 0.059 / 0.171 / 1.2% | **0.060 / 0.175 / 1.4%**; FT 0.014 / 0.024; RHT 0.289 / 0.353 |
| logistic router (robustness) | — | 0.2303 / 0.4668 |

Baseline differences are the known key-set effect (paper macro values were computed on 267,626 keys). Recommend
switching Table 1 to the common-key values above so every row is on the same 268,136 functions.

**Scorer parity:** own F1 vs the `f1_v2` column stored by `a4_predict.py`: identical on all rows for every head.
**kNN provenance:** index = 190,133 train-tier rows, 0 binaries from val/test; recomputed top-1 equals the stored
prediction on 99.5% of 278,753 rows (rest fp16 ties); stored confidence = recomputed cosine to 3e-5.
**Controlled context comparison:** address and caller/callee inputs have byte-identical bodies on 100% of test rows.

## 3. Selective prediction — REPRODUCED WITH SEED SPREAD
Paper: F1@5% 0.95, @10% 0.90, @20% 0.72, ECE 0.036. Audit (5 seeds of router + regressor):
F1@5% 0.931–0.950 (mean 0.942), @10% 0.899–0.902, @20% 0.720–0.728, ECE 0.026–0.032.
Ranking by head confidence alone gives 0.939 at 5%. Report the seed mean ("0.94") or the range.

## 4. Name visible in the input — MUST BE DISCLOSED
LineageBench test (268,136): 3.1% of functions contain their own canonical name in the decompiled *body*
(2.86% inside a string literal, e.g. `"ngx_ssl_password_callback() is called ..."`; 0.16% as a substring of a
linker-visible callee or data symbol, e.g. `ngx_http_upstream_add(`); 0.1% in the context digest only.
Generation head F1 0.73 / EM 48% on these rows vs 0.20 / 4.6% elsewhere; 25% of its exact matches fall in this 3.1%.
Retrieval hits are not driven by it (5.7% of R exact matches). Excluding them, routed EM 10.7% → ≈10.0%; F1 0.2355 → 0.220.
Punstrip test (23,732 with input): 9.9% contain the name (7.1% string literals such as `__assert_fail(..., "and_loop")`,
2.0% substring false positives such as `_start` in `__libc_start_main`); system F1 0.93 on them vs 0.27 elsewhere.
25.3% of Punstrip test functions are linker-visible; masking removed the label from the body in all of them (BLens's
"full" setting keeps these rows, "strict" drops them — already reported both ways).
This is genuine content of the stripped binary and every compared system receives the same input, but the paper should
state the share and the effect (one sentence in §5 setup and one in Threats).

## 5. Provenance issue — "single backbone"
The retrieval embeddings (`results/c_lmemb_knn/*_emb.pt`, 2026-09-02) were produced by the encoder of checkpoint
`a4_codet5p220m_modctx_v1` (raw-name targets), while the generation head is `a4_codet5p220m_modctx_dm_v1`
(canonical/demangled targets). Inputs are identical (checked on 3,000 rows), so the two are sibling fine-tunes of the
same base model rather than literally one model. Either re-embed with the adopted checkpoint (planned anyway for the
caller/callee switch) or reword "one fine-tuned model" to "one backbone, two fine-tunes".

## 6. Punstrip — PASS
Stored score report: ours 0.5493 full / 0.4666 strict; BLens csv reproduces the published 0.4606 / 0.2935. Own scorer on
`system_preds.tsv` was blocked by a path bug in the job and run by hand instead: results above (§4) are from that run.

## Paper edits implied
1. Table 1 baseline rows → common-key values; footnote that all rows share 268,136 functions.
2. RQ4: 0.95 → 0.94 (range 0.93–0.95 over seeds), ECE 0.03; mention seed spread of the routed F1 (±0.001).
3. Table 7 "none" row → 0.185 / 0.368.
4. Corpus counts: "997 / 611 binaries assigned; 956 / 610 with scored functions after deduplication".
5. Add name-in-input disclosure (LineageBench 3.1%, Punstrip 9.9%) to §5 setup and Threats.
6. Fix or reword the single-backbone claim (§1, §4, §8).
7. Optional: Punstrip 33.7% of test names occur in its training split (supports the reuse argument).
