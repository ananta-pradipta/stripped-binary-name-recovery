# Analysis of "HyDRA FSE Novelty-Strengthening Instructions (points 3, 4, 6, 9)"

Date: 2026-09-29. Paper state: v4.4d (paper repository), text ends p.18, 41 refs. Nothing in the paper has been edited for this document yet.

Both new analyses were run from the frozen caller/callee prediction dumps (`results/dualhead_v2/final_cg/predictions/`) with `scripts/ctx_checks/novelty_analyses.py`; output `novelty_analyses.json`. The router was refit locally with the paper's recipe (seed 42) and reproduces the routed function-level F1 exactly (0.2374 vs 0.237 in the paper); the share routed to retrieval is 13.7%, inside the paper's five-seed range (13.9–15.7%).

## Overall verdict

| Item | Doc's decision criterion | Result | Recommendation |
|---|---|---|---|
| 1 Matched-name FT vs RST | RST clearly stronger for the same names, paired CI > 0 | Δ retrieval F1 +0.236, 95% CI [0.193, 0.280] | **Promote** (compact 4-row table or 3 sentences after Table 7) |
| 2 Similarity crossover | R advantage rises with s1, router share follows | G leads in deciles 1–9, R leads only in decile 10; router share 0.6% → 27% → 89% | **Promote, as a table, framed as a threshold not a gradual crossover** |
| 3 Two-factor LineageBench framing | keep regardless | Table 7 already supports it | **Agree**; wording changes in abstract, intro, contribution 2, §sec:benchmark, Related Work |
| 4 Selective naming secondary | keep regardless | Paper already complies almost entirely | **Agree**; 2–3 sentence touch-ups only |

## 1. Matched-name FT vs RST retrieval analysis

Population: test functions in the seen category whose canonical name occurs in both FT and RST test packages.

| | value |
|---|---|
| shared canonical names | 393 |
| FT functions / packages | 2,033 / 45 |
| RST functions / packages | 2,675 / 21 |
| all seen functions (dump) | 33,479 (FT 4,481, RST 28,998) |

Macro-average over names (main result), paired bootstrap over names, 10,000 resamples:

| Matched seen-name analysis | FT | RST | RST − FT | 95% CI | names RST > FT / tie / FT > RST |
|---|---:|---:|---:|---|---|
| Retrieval F1 | 0.673 | 0.909 | +0.236 | [0.193, 0.280] | 36% / 59% / 5% |
| Retrieval exact match | 0.643 | 0.900 | +0.257 | [0.212, 0.302] | 35% / 60% / 5% |
| Top-1 similarity s1 | 0.950 | 0.977 | +0.027 | [0.023, 0.031] | 81% / 1% / 18% |
| Similarity margin s1 − s2 | 0.008 | 0.012 | +0.004 | [0.003, 0.006] | 68% / 1% / 32% |
| (Generation F1, same functions) | 0.489 | 0.680 | +0.191 | [0.150, 0.232] | 42% / 44% / 14% |

Function-weighted: retrieval F1 0.628 (FT) vs 0.924 (RST).

Reading:
- The doc's promotion criterion is met: CI well above zero on the main metric. The conclusion "retrieval remains stronger on related software even after controlling for the identifier itself" is supported.
- Honest caveats that must go in the text: (a) the median difference is 0 because 59% of the shared names are retrieved perfectly in both settings (gnulib helpers such as `quotearg_*`, `xalloc_die`, `close_stdout`); the effect comes from the other 41% (e.g. `main`: FT 0.475 vs RST 0.919; `signal_handler` 0.00 vs 1.00; `safe_read` 0.44 vs 1.00). (b) Generation improves on the same names too (+0.19), so the RST precedent is "closer" for both heads; the retrieval effect is larger, which is the point. (c) The matched names are not the same functions, only the same identifiers, which is exactly the confound the analysis is meant to remove.
- Count discrepancy to resolve before quoting: the dump's `name_seen` column gives 4,481 FT seen functions, the paper's canonical category (Table 7) gives 4,680. Same RST count (28,998). The paper numbers must come from a rerun of the analysis inside `final_system_tables.py` on the cluster with the canonical category assignment and the canonical router choices (one CPU job, ~20 min). Local numbers will move slightly.

## 2. Retrieval-similarity crossover

Test tier binned into s1 deciles (26.8K functions each):

| Decile | s1 range | R F1 | G F1 | routed | R − G | % to R | seen share |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.619–0.833 | 0.030 | 0.129 | 0.129 | −0.100 | 0.6 | 1.1 |
| 2 | 0.833–0.860 | 0.038 | 0.144 | 0.144 | −0.106 | 1.7 | 1.5 |
| 3 | 0.860–0.879 | 0.037 | 0.144 | 0.144 | −0.107 | 1.7 | 1.7 |
| 4 | 0.879–0.896 | 0.035 | 0.128 | 0.129 | −0.093 | 2.0 | 2.0 |
| 5 | 0.896–0.911 | 0.039 | 0.155 | 0.156 | −0.116 | 2.7 | 2.5 |
| 6 | 0.911–0.924 | 0.046 | 0.178 | 0.181 | −0.132 | 2.4 | 3.2 |
| 7 | 0.924–0.936 | 0.048 | 0.184 | 0.188 | −0.136 | 3.4 | 3.4 |
| 8 | 0.936–0.948 | 0.060 | 0.159 | 0.165 | −0.099 | 6.4 | 5.3 |
| 9 | 0.948–0.970 | 0.190 | 0.227 | 0.260 | −0.037 | 26.8 | 18.1 |
| 10 | 0.970–1.000 | 0.877 | 0.690 | 0.878 | +0.186 | 88.8 | 86.0 |

Finer bins near the top: R − G is −0.08 at s1 0.94–0.96, +0.04 at 0.96–0.97, +0.20 at 0.97–0.98 and stays +0.15…+0.21 above; the crossover sits at s1 ≈ 0.96–0.97.

Reading:
- The doc's criterion is met in direction (retrieval advantage rises, router share rises with it) but the shape is a threshold, not a smooth crossover: eight deciles are flat, then retrieval takes over in one decile. A 10-point line plot would be mostly two flat lines, so the compact table (or a figure over s1 ≥ 0.90 only) is the right presentation; I recommend the table.
- The routed system is at or above the better head in every decile, and in decile 9, where the heads are close, it is above both (0.260 vs 0.227 / 0.190; oracle 0.295). That is the concrete evidence for per-function routing.
- Seen share tracks s1 (1% → 86%), so a reviewer will ask whether s1 is a seen/novel proxy. Two sub-analyses answer it: within seen names retrieval beats generation from decile 2 upward (0.36 vs 0.27) and the router's retrieval share rises from 1% to 88%; within novel names generation wins everywhere. And the 2D grid shows the router uses c_gen as well: at s1 ≥ 0.95 with c_gen ≥ 0.8 the heads tie (0.833 vs 0.846) and the router sends 66% to retrieval, at c_gen 0.2–0.5 retrieval wins (0.269 vs 0.104) and the router sends 63%. Together with the existing "+0.001 with the true seen flag" result this supports "the router tracks precedent quality rather than a seen/novel rule". I would not include the 2D plot (dense); one sentence from it is enough.
- Wording: use "tracks/adapts to", as the doc says; never "identifies the better head".

## 3. Two-factor LineageBench framing — agree, with two cautions

The current draft already has most of the ingredients: contribution 2 says "making software relatedness an explicit evaluation factor" and reports identifier novelty; Table 7 is in RQ2; §sec:benchmark explains the two settings; Construct validity already says the transfer setting is related to identifier novelty rather than independent of it. Changes are wording:
- abstract: one clause "… along two factors, software relatedness and identifier novelty";
- intro (end of the LineageBench paragraph): the doc's "existing evaluations usually report one aggregate score or control only one source of overlap … jointly reports …" sentence, qualified as "does not jointly separate both factors under one protocol";
- contribution 2 bullet → "A two-factor lineage-aware evaluation protocol …" (doc wording);
- §sec:benchmark: the two factor questions in SE language ("Is related software represented in training?" / "Is the target identifier represented in the training-name vocabulary?");
- RQ2 after Table 7: the strong interpretation ("Name familiarity alone does not explain retrieval success …") plus, since analysis 1 supports it, "the gap persists when the same canonical names are compared across FT and RST";
- Related Work (evaluation methodology): add "LineageBench does not treat reuse only as contamination to remove; it measures transfer to related software as its own setting and reports identifier novelty separately";
- conclusion: the doc's final novelty statement (§7 of the doc) in place of the current two-axis sentence.

Cautions: (1) keep the Construct sentence that the factors are related, not independent (the doc forbids "independent"; the doc's own §7 says "measured independently", which I would render as "measured separately"). (2) Do not let "two-factor" creep into the title; the current title stays.

## 4. Selective naming secondary — already the case

Checked against the doc's list: abstract has exactly one sentence; no separate contribution bullet (it sits inside contributions 1 and 3); Fig. 2 presents it as the last workflow stage; RQ4 reports F1 at 5/10/20% and ECE; Discussion's "Confidence" paragraph already gives the analyst-workflow reading; Related Work cites Geifman & El-Yaniv, Guo et al., Spiess et al. and says the estimator exists because decoder confidences are miscalibrated. Remaining touch-ups: (a) C3 in §2.3 is phrased as a "challenge"; rephrase as a workflow requirement so it does not read as a claimed novelty; (b) add the one-sentence acknowledgement "selective prediction is a standard technique that HyDRA applies to function-name recovery" in §sec:router; (c) keep "0.98 F1 on the top 5%" but never without "top 5%".

## Page budget

The paper is at the 18-page text limit. The two additions cost roughly 14 lines (matched-name table + 3 sentences) and 18 lines (decile table + 4 sentences). Candidates to trim: the two lowest-value example rows in Table 2, the sensitivity sentence on the RST cutoff (keep the number in the Construct paragraph only), and the second router-variant sentence in RQ3. I will confirm the exact trims after the numbers are canonical.

## Proposed order

1. Add the two analyses to `final_system_tables.py` and rerun on the cluster (CPU) so the paper numbers use the canonical categories and router choices; 20–30 minutes.
2. Insert the two compact tables and the interpretation sentences in RQ2 (v4.5a).
3. Apply the two-factor wording (abstract, intro, contribution 2, §sec:benchmark, Related Work, conclusion) and the selective-naming touch-ups (v4.5b).
4. Trim to p.18, rebuild, render-check, number audit, push the paper, mirror to the anonymous branch.
