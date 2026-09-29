# Analysis of "HyDRA Ext-Call Paradox Novelty Experiment Plan" (2026-09-29)

Verdict in one line: the plan is scientifically sound and its gates are the right ones, but it cannot inform the FSE submission (Oct 2). It is a post-submission study of roughly 130 A100-hours and 3–5 weeks of wall-clock on the hz79 queue, and the cheapest first step is a 1-GPU-hour inference-time knockout on the frozen model that can falsify the hypothesis before any retraining.

## 0. Baseline frozen (done)

| Item | Location |
|---|---|
| Paper v4.5c PDF, saved copy | `paper/fse/hydra_fse_baseline_pre_extcall_2026-09-29.pdf`, SHA-256 `4b0191bc…69cb5` (the SHA in the plan, `6c0d631a…`, is the copy on your side; the two PDFs should be byte-identical only if you saved the Discord attachment unchanged) |
| Paper repo tag | NJIT `paper-v4.5c` = 758b814 |
| Code repo tag | `hydra-v4.5c-final-system` = 6cab060 (main); anonymous branch acb0eea |
| Wulver snapshot (2.8 GB) | `/project/hz79/_shared/cs785/snapshots/hydra_v45c_20260929/`: generation checkpoint `a4_codet5p220m_ctxcallgraph_dm_v1/best` (tokenizer included), Punstrip checkpoint `a4_punstrip_ctxcallgraph_v1/best`, retrieval index embeddings `c_lmemb_knn_cg/` (train/val/test), prediction dumps for both corpora, `system_cg/` (Punstrip system), `ctx_layout/` (all tables JSON), `manifests_baseline_protocol_v2/` (train/val/test manifests + PROTOCOL.md), `scripts/` (training, prediction, digest builders, scorer), `MANIFEST.sha256` (181 files; model weights being hashed in the background) |
| Local frozen dumps | `results/dualhead_v2/final_cg/` (predictions, fnrecords_cg.tsv, all JSON) |

The router and quality estimator are not checkpoints: they are refit deterministically (seed 42) from the validation dumps by `final_system_tables.py`, which is in the snapshot. Environment: `~/phd-research-gpu-env` on Wulver, CodeT5+ 220M from `baselines/hf_local/codet5p-220m`.

## 1. What the existing evidence already says (no new runs)

1. **The flat caller/callee context helps in both settings.** On the official test, the digest adds +0.029 function-level F1 overall and +0.024 on far transfer; by subtraction the RST gain is about +0.05. On Punstrip (all far transfer) the same digest adds +0.014 function-level and +0.036 package-level F1 over no context (0.373/0.584 → 0.386/0.621 on the generation head), and +0.028 package-level over random context (CI above zero). So the combined S+E context is not a harmful shortcut under transfer. The plan's hypothesis therefore has to rest on the E share alone, and on its being *net negative* on FT while S carries the gain.
2. **The digest is mostly strings.** On a 22K-function test sample, about 25% of digest tokens are library-call-like (`lock`, `unlock`, `open`, `read`, `log`, plus Ghidra artefacts such as `concat44`, `sub1612` that the current builder lets through) and 75% are string-derived; 21% of non-empty digests are majority call-like; 27% of digests are empty. Two consequences: (a) the E stream is small, so even a strong E effect will move the aggregate by little; (b) the builder's call regex admits decompiler pseudo-calls, which any E/S split must clean first.
3. **Source-tagging was already tried and was a wash.** Plan §10 C1 (source markers, no gate) corresponds to our B4 "typed signatures" variant (`api: … str: … code: …` per neighbour): −0.004 package F1 vs the flat digest, CI [−0.010, +0.002]; B1 role markers +0.001, B2 balanced budgets −0.000, B3 IDF-ranked signatures −0.000. Separation alone does not help; only a learned gate (C2) is untested.
4. **No evidence that context hurts where it is uninformative.** On functions with no resolved caller or callee the flat-context head scores 0.304 vs 0.299 without context; the address-window head scores 0.335 on the same functions. Nothing in the strata suggests the model is misled by context it should ignore.
5. **The CCS paradox concerned the target's own PLT calls**, encoded as a separate feature stream without any caller/callee context. In the current model the target's library calls are plain text inside the decompiled body and are never removed. The plan's §4 scope statement is right to call the new question "interprocedural external-call context", but that is a weaker analogue: the direct analogue would be masking library-call names *in the target body*, which the plan leaves unchanged.

Net: prior evidence makes the strong paradox (Δ_E^FT < 0) unlikely; the "transfer-dependent utility" outcome (E helps RST more than FT) is plausible because the whole context already shows that pattern. Under the plan's own §7 rule, that outcome only justifies a gate "if the interaction is robust and large enough", and item 2 caps how large it can be.

## 2. Cost and schedule

| Stage | Runs | GPU-hours (A100, ~6.5 h per 3-epoch fine-tune + ~1 h predict) |
|---|---|---|
| A: A0–A3 × 3 internal folds | 12 | ~90 |
| B: specificity/ambiguity/agreement | CPU | — |
| C: C1, C2 × 3 folds (C1 can reuse B4 evidence; C3 unnecessary if absent sources are omitted) | 6 | ~45 |
| Final: full-tier retrain + Punstrip retrain + re-embedding of the 190K index + Punstrip index | 2 + embeddings | ~20 |
| Total | ~20 | ~155 |

hz79 `gpu` currently has 82 pending jobs; the last full-A100 job waited about two days. The course partition offers only 10 GB MIG slices, on which 220M fine-tuning at the current recipe (bs 4, fp32, 1280 tokens) OOMs; bf16 + batch 2 + gradient checkpointing might fit but changes the recipe. Realistic wall-clock: 3–5 weeks. The FSE deadline is in three days, so this study cannot change the submission; the plan's §17 default (submit the frozen v4.5c) holds regardless.

## 3. Design points to change or add before starting

1. **Add a Stage 0 that needs no training (1 GPU-hour).** Run the frozen generation head on the official validation tier (10 packages, 3 related / 7 far) and on the internal dev split once it exists, with the digest rewritten at inference time: (i) digest without E tokens, (ii) digest without S tokens, (iii) empty digest, (iv) target body with library-call names replaced by a placeholder. Compare per-setting F1 against the unmodified run. If removing E never helps far-transfer packages, the strong paradox is falsified at inference level and Stage A should be reduced to A0/A1/A2 on one fold as a confirmation. The retrieval head can be probed the same way by re-embedding the validation tier (minutes).
2. **Clean the E definition first.** Exclude Ghidra pseudo-calls (`concat*`, `sub*`, `ZEXT*`, `SEXT*`, `CONCAT*`) and case-fold; otherwise the E stream is contaminated by decompiler artefacts that are neither strings nor library calls.
3. **Internal folds are thin on the related-software side.** Sixteen families cover 35 packages; 23 of those are RST test packages and 2 are in validation, leaving roughly 10 family members in training, i.e. only a handful of families with two or more training members. Three folds each holding out one family member give an RST-dev of 2–4 packages per fold. Report that honestly; the FT-dev side (singletons) is fine. The +0.01 package-F1 selection threshold in §12 is inside the noise band we measured for the B-variants on 50 test packages (±0.005 CI half-width); on 10–15 dev packages the half-width will be ±0.01 or worse, so require the pooled three-fold CI to exclude zero, not a point estimate.
4. **Gate placement and size.** Scalar gates on mean token embeddings before the encoder are cheap to add through `inputs_embeds` in the HF CodeT5+ forward and preserve one-pass inference and the shared retrieval embedding, as the plan intends. Two risks to log from the first run: gates saturating at 1 (the 40 context tokens are a small fraction of a ≤1280-token input, so the loss gradient on the gate is weak), and the retrieval index having to be rebuilt for every candidate (already budgeted above).
5. **Keep the E-only target-body knockout (Stage 0 iv) even if the interprocedural E effect is null.** It is the closest test of the original CCS claim and costs nothing; if it shows a far-transfer-specific dependence on library-call names in the body, that is a different, publishable finding about shortcut reliance without any gate.
6. **Paper handling.** Agree with §15–§17. Even in the success case the FSE paper should not be reopened before reviews; the mechanism would go into the camera-ready only if reviewers ask for it or into the next submission.

## 4. Recommendation

- Submit FSE with v4.5c (frozen above). Nothing in this plan is on the submission's critical path.
- After submission: Stage 0 knockouts on the frozen model first (one job, results within a day of queue time). Decide on Stage A only if the E knockout helps far-transfer packages or hurts them by clearly more than related ones.
- If Stage A is run, use the B-variant infrastructure (`cg_variants_build.py`, `cg_variants_analyze.py`) for the S/E split and the bootstraps; add the internal fold builder to the protocol scripts so the folds are reproducible.
- Budget 155 GPU-hours and 3–5 weeks; do not start Stage C without the Stage A interaction CI excluding zero in at least two folds.
