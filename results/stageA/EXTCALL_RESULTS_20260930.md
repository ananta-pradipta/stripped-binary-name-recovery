# Study 2: Neighbor External-Call Transfer Study, Results Export (2026-09-30 03:15 ET)

> Renamed 2026-09-30 04:40 ET at the user's request. This study manipulates the library calls of a function's CALLERS and CALLEES and compares related-software vs far transfer. It does **not** test the CCS paper's ext-call paradox (target function's own PLT calls, in-distribution vs cross-project); that is Study 1 (`results/ccs_ext/`). Results here must not be described as confirming or rejecting the CCS paradox.

Status: **Stage 0 complete; Stage A training in progress** (12 of 12 runs healthy, dev scores expected 2026-09-30 ~14:00–15:00 ET). No paper change; frozen baseline v4.5c intact (code tag `hydra-v4.5c-final-system`, paper tag `paper-v4.5c`, Wulver `snapshots/hydra_v45c_20260929/`).

## Question

Does named external/library-call context from a function's callers and callees help on related software but hurt under far transfer (the "ext-call paradox" of the CCS model), in the current CodeT5+ HyDRA?

Plan §7 strong-paradox criterion: gain from library-call context positive on related software (RST), negative on far transfer (FT), interaction CI above zero, consistent across folds.

## Stage 0: inference-time knockouts on the frozen final model

Setup: frozen generation head `a4_codet5p220m_ctxcallgraph_dm_v1` (the adopted caller/callee head), official validation tier (10,617 functions; FT 9,532 functions in 7 packages, RST 1,085 in 3). Context rewritten at inference only; no retraining.

| Input variant | F1 fn | F1 pkg | FT F1 fn | FT F1 pkg | RST F1 fn | RST F1 pkg | Seen F1 | Novel F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full digest (reference) | 0.216 | 0.366 | 0.161 | 0.211 | 0.693 | 0.728 | 0.642 | 0.120 |
| Neighbour library calls removed (strings only) | 0.213 | 0.367 | 0.159 | 0.210 | 0.692 | 0.733 | 0.631 | 0.120 |
| Neighbour strings removed (library calls only) | 0.201 | 0.344 | 0.151 | 0.204 | 0.641 | 0.672 | 0.614 | 0.109 |
| No digest | 0.191 | 0.342 | 0.142 | 0.209 | 0.615 | 0.652 | 0.578 | 0.104 |
| Full digest, library calls in target body masked | 0.189 | 0.310 | 0.146 | 0.183 | 0.566 | 0.608 | 0.547 | 0.109 |

Change relative to the full digest (function-level F1):

| Knockout | FT | RST | RST − FT |
|---|---:|---:|---:|
| Remove neighbour library calls | −0.003 | −0.002 | +0.001 |
| Remove neighbour strings | −0.010 | −0.053 | −0.043 |
| Remove whole digest | −0.019 | −0.079 | −0.060 |
| Mask library calls in target body | −0.015 | −0.127 | −0.112 |

The reference row reproduces the stored validation score of the frozen model exactly (FT 0.1613, RST 0.6934). Full per-variant numbers including exact match: `stage0_knockout.csv`.

### Findings

1. **No strong paradox at inference level.** Removing the callers'/callees' library calls does not improve far transfer (−0.003 fn, −0.001 pkg); it barely changes anything. In the current model those tokens are close to inert.
2. **Strings carry the caller/callee digest.** Removing them costs 5× more on RST than on FT.
3. **The target's own library calls matter much more than the neighbours'.** Masking them costs 0.015 on FT and 0.127 on RST. They help both settings and help related software about eight times more: *transfer-dependent utility*, not a paradox (far transfer is hurt, not helped).

### Caveats

- Knockouts create inputs the model never saw in training (especially the `ext_call(` placeholder in the body), so they measure the trained model's reliance on each source, not what a model trained without it would do. Stage A answers the latter.
- The official validation tier has only 3 RST packages; package-level FT differences within ±0.005 are noise.

## Stage A: retrained single-source variants on internal train-only folds (running)

Folds hold out 10 training packages each (disjoint); dev functions filtered like LineageBench (body dedup against fold-train, linker-visible names dropped); setting assigned per fold with the official rule (family member in fold-train, or ≥60% of canonical names in fold-train).

| Fold | RST dev | FT dev | Fold-train |
|---|---|---|---|
| f1 | coreutils2 (2,035 fns) | bash, cflow, curl, gzip, htop, jq, nano, strace, which (12,288) | 166K |
| f2 | binutils2 (6,556) | diffutils, grep, groff, libarchive, lua, screen, texinfo, time, wget (16,227) | 163K |
| f3 | coreutils, zlib (6,867) | gnuchess, less, lz4, m4, mailutils, nginx, pcre2, rcs (10,823) | 168K |

Borderline FT packages (≥50% but <60% names in fold-train): cflow 0.597, m4 0.576, gzip 0.551, time 0.533; the analysis also reports a 50% grouping.

Variants per fold, same recipe as the final head (CodeT5+ 220M, effective batch 32, bf16, 1,280 tokens, 3 epochs, seed 42):
A0 empty digest · A1 neighbour strings only · A2 neighbour library calls only (decompiler artefacts removed) · A3 adopted flat digest.
Digest size on the training tier: strings mean 12.3 tokens (36% empty); library calls mean 4.0 tokens (45% empty).

Progress at 03:15 ET (validation F1 is on each fold's in-distribution checkpoint-selection slice, not the dev split; interim only):

| Fold | Variant | Step | Val-slice F1 @ step 4,000 |
|---|---|---|---:|
| f1 | empty | 5,700 / 15,572 | 0.422 |
| f1 | strings | 5,700 / 15,572 | 0.454 |
| f1 | calls | 4,400 / 15,572 | 0.440 |
| f1 | callgraph | 5,700 / 15,572 | 0.457 |
| f2 | empty | 5,800 / 15,245 | 0.403 |
| f2 | strings | 4,400 / 15,245 | 0.438 |
| f2 | calls | 5,700 / 15,245 | 0.421 |
| f2 | callgraph | 5,700 / 15,245 | 0.440 |
| f3 | empty | 5,800 / 15,773 | 0.314 |
| f3 | strings | 5,700 / 15,773 | 0.325 |
| f3 | calls | 4,500 / 15,773 | 0.318 |
| f3 | callgraph | 5,700 / 15,773 | 0.328 |

Three runs (f1 calls, f2 strings, f3 calls) are on slower GPU slices and may hit the 20 h limit near the end of epoch 3; fallback jobs then score the dev split with the last saved best checkpoint (saved every 2,000 steps), flagged as a deviation if used.

Decision after Stage A (plan §7): strong paradox → Stage B/C; transfer-dependent utility → gating only if the interaction is robust; neither → stop and keep v4.5c.

## Files

- `results/stageA/stage0_knockout.csv`: Stage 0 numbers
- `results/dualhead_v2/final_cg/EXTCALL_PLAN_ANALYSIS_20260929.md`: analysis of the plan
- `scripts/stageA/`: fold builder, knockout, training jobs, analysis
- Wulver: `dh2/results/stageA/folds.json`, `dh2/results/a4_stage0_*/`, `dh2/results/a4_stageA_<fold>_<variant>_dev/` (when done)
