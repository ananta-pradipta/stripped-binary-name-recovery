# CCS External-Call Paradox Replication in CodeT5+ HyDRA (Study 1)

Date: 2026-09-30 (UTC). Status: primary T0/T1 experiment complete for 3 seeds (42, 123, 7). The 2×2 factorial (no-neighbour-context pair) is running.

## Verdict

**The CCS external-call paradox does not reproduce in the current CodeT5+ HyDRA (Case B of the instructions, with strong attenuation).**

The target function's own imported calls help in-distribution (Δ F1 +0.017, CI [+0.009, +0.035]) **and** help cross-project (Δ F1 +0.0035, CI [+0.002, +0.006]). The cross-project Δ is positive with a CI excluding zero, and has the same sign in every seed, in both RST and FT, and at function and package level. The CCS sign pattern (Δ_seen > 0, Δ_xproj < 0) is therefore absent.

What does survive is the *attenuation*: the benefit is about 5× smaller cross-project than in-distribution at function level (3× at package level), and the interaction Δ_ID − Δ_XPROJ is positive with a CI excluding zero (+0.014 F1, CI [+0.005, +0.032]). Target external calls are a *transfer-dependent* but not a harmful signal.

Wording for the paper, per the decision rule (§24): *"The external-call degradation observed in the earlier HyDRA architecture does not reproduce under the current CodeT5+ formulation: target external calls still help most on seen packages, but their benefit shrinks rather than reverses on cross-project software."*

Caveat that must be resolved before this is final: CCS measured the paradox **without** caller/callee context (Model 2 → 3), and attributed its resolution to that context. T0/T1 here keep the adopted caller/callee digest (as the instructions require), i.e. they correspond to B01/B11 of the factorial. The B00/B10 pair (no digest, 3 seeds) is running; if target calls hurt cross-project only without the digest, the correct statement becomes "the paradox exists in CodeT5+ but the caller/callee digest resolves it", which is the CCS story.

## Definitions (sources are kept separate)

- **Target ext calls (manipulated):** the target function's own imported functions: names in the stripped ELF's dynamic symbol table with type FUNC and section UND (PLT imports; the CCS paper's E_i), read with `readelf --dyn-syms` for all 1,670 binaries.
- **T1 TargetExt:** current input (caller/callee digest + masked Ghidra body).
- **T0 NoTargetExt:** identical, but every imported-function name in the **target body** is replaced by `EXT_CALL` outside string and character literals. Call sites and their positions are kept; internal calls (`FUN_…`), strings and the caller/callee digest are untouched. The transform is applied identically to train, validation and evaluation rows.
- **Not manipulated:** neighbour (caller/callee) external calls, strings and internal-function context. Neighbour ext calls are studied separately in Study 2 ("Neighbor External-Call Transfer Study"), which must not be cited as evidence about the CCS paradox.

Target functions with ≥1 imported call: train 45%, ID 42%, XPROJ test 36%.

## Evaluation regimes

- **Seen (ID):** one held-out build (a compiler/optimisation variant) of each of 59 randomly chosen training programs (seed 20260930), with the program's other builds kept in training (the CCS binary-level split). Deduplicated against the reduced training set (−857 bodies) and linker-visible names dropped (−281): 7,306 functions in 20 packages (libxml2 3,760). 95% of their names occur in training.
- **XProj:** the official LineageBench test tier, 268,136 functions in 50 held-out packages; RST 44,670 functions (23 packages), FT 223,466 (27 packages).
- **Training:** official training tier minus the ID builds, 181,689 functions, identical for T0 and T1.
- **Checkpoint selection:** official validation tier (the rule used for the adopted head), same for T0 and T1; no test data used.

## Main result (§14)

Pooled Δ = mean over seeds per function, then package-cluster bootstrap (4,000 resamples: packages, then functions within packages). Package-level CI: package bootstrap.

| Regime | T0 NoTargetExt | T1 TargetExt | Δ TargetExt (pooled, 3 seeds) | 95% CI | Δ per seed (42 / 123 / 7) |
|---|---:|---:|---:|---|---|
| Seen (ID) F1 | 0.712 | 0.729 | +0.0172 | [+0.009, +0.035] | +0.022 / +0.013 / +0.017 |
| Seen (ID) F1 pkg | 0.615 | 0.640 | +0.0253 | [+0.014, +0.040] | +0.029 / +0.024 / +0.023 |
| Seen (ID) EM | 0.204 | 0.222 | +0.0170 | [+0.004, +0.051] | +0.020 / +0.014 / +0.017 |
| XProj F1 | 0.209 | 0.213 | +0.0035 | [+0.002, +0.006] | +0.003 / +0.005 / +0.002 |
| XProj F1 pkg | 0.393 | 0.401 | +0.0086 | [+0.004, +0.014] | +0.010 / +0.008 / +0.008 |
| XProj EM | 0.058 | 0.060 | +0.0014 | [+0.001, +0.005] | +0.002 / +0.002 / +0.001 |
|   RST F1 | 0.548 | 0.554 | +0.0056 | [+0.002, +0.014] | +0.006 / +0.006 / +0.005 |
|   RST F1 pkg | 0.670 | 0.680 | +0.0092 | [+0.003, +0.015] | +0.013 / +0.005 / +0.010 |
|   RST EM | 0.268 | 0.275 | +0.0066 | [+0.002, +0.015] | +0.006 / +0.010 / +0.004 |
|   FT F1 | 0.142 | 0.145 | +0.0031 | [+0.002, +0.005] | +0.002 / +0.005 / +0.002 |
|   FT F1 pkg | 0.156 | 0.164 | +0.0082 | [+0.002, +0.017] | +0.008 / +0.011 / +0.006 |
|   FT EM | 0.016 | 0.017 | +0.0004 | [-0.000, +0.002] | +0.001 / +0.001 / +0.000 |

### Interaction (seen vs cross-project; §10)

| Interaction | Metric | Point | 95% CI |
|---|---|---:|---|
| Δ_ID − Δ_XPROJ | F1 fn | +0.0137 | [+0.005, +0.032] |
| Δ_ID − Δ_XPROJ | F1 pkg | +0.0167 | [+0.004, +0.032] |
| Δ_ID − Δ_XPROJ | EM fn | +0.0156 | [+0.002, +0.049] |
| Δ_ID − Δ_XPROJ | EM pkg | +0.0246 | [+0.009, +0.043] |
| Δ_ID − Δ_FT | F1 fn | +0.0141 | [+0.006, +0.032] |
| Δ_ID − Δ_FT | F1 pkg | +0.0171 | [+0.003, +0.033] |
| Δ_ID − Δ_FT | EM fn | +0.0166 | [+0.003, +0.051] |
| Δ_ID − Δ_FT | EM pkg | +0.0270 | [+0.012, +0.046] |
| Δ_ID − Δ_RST | F1 fn | +0.0116 | [-0.000, +0.030] |
| Δ_ID − Δ_RST | F1 pkg | +0.0161 | [+0.003, +0.032] |
| Δ_ID − Δ_RST | EM fn | +0.0104 | [-0.006, +0.044] |
| Δ_ID − Δ_RST | EM pkg | +0.0216 | [+0.006, +0.041] |
| Δ_RST − Δ_FT | F1 fn | +0.0025 | [-0.002, +0.011] |
| Δ_RST − Δ_FT | F1 pkg | +0.0010 | [-0.009, +0.009] |
| Δ_RST − Δ_FT | EM fn | +0.0062 | [+0.002, +0.015] |
| Δ_RST − Δ_FT | EM pkg | +0.0054 | [-0.001, +0.011] |

## Per-package cross-project deltas (§15)

11 of 50 packages have a negative mean Δ; the most negative is −0.020 (units2, 282 functions). No single package drives the aggregate.

| Package | Transfer | n | Δ F1 (T1 − T0, mean of 3 seeds) |
|---|---|---:|---:|
| units2 | RST | 282 | -0.0195 |
| lighttpd | FT | 1,632 | -0.0130 |
| patch2 | RST | 495 | -0.0110 |
| psmisc | RST | 250 | -0.0107 |
| tdb | FT | 140 | -0.0089 |
| diffutils3 | RST | 94 | -0.0074 |
| pv | FT | 73 | -0.0068 |
| sbase | FT | 388 | -0.0034 |
| atop | FT | 669 | -0.0019 |
| expat | FT | 1,977 | -0.0008 |
| fossil | RST | 16,189 | -0.0005 |
| file | FT | 12 | +0.0000 |
| nginx126 | RST | 849 | +0.0005 |
| lmdb | FT | 2,270 | +0.0007 |
| libsodium | FT | 9,363 | +0.0008 |
| mbedtls | FT | 30,322 | +0.0012 |
| cvs | FT | 4,094 | +0.0013 |
| sysstat | FT | 1,105 | +0.0014 |
| openresty | RST | 5,028 | +0.0014 |
| nginx114 | RST | 960 | +0.0017 |
| bdb | FT | 96,210 | +0.0023 |
| bsdtar | RST | 1,069 | +0.0028 |
| angie | RST | 3,467 | +0.0034 |
| tengine | RST | 2,046 | +0.0036 |
| nginx118 | RST | 3,438 | +0.0040 |
| icu | FT | 48,361 | +0.0041 |
| tinycc | FT | 1,526 | +0.0042 |
| dash | RST | 1,417 | +0.0044 |
| tcsh | FT | 3,068 | +0.0048 |
| mutt | FT | 4,587 | +0.0048 |
| mksh | FT | 1,637 | +0.0049 |
| gettext | FT | 6,711 | +0.0051 |
| lsof | FT | 713 | +0.0082 |
| byacc | FT | 131 | +0.0086 |
| gzip2 | RST | 282 | +0.0153 |
| gdbm | FT | 1,309 | +0.0156 |
| recutils | FT | 3,577 | +0.0171 |
| jansson | FT | 3,198 | +0.0176 |
| gawk2 | RST | 2,300 | +0.0179 |
| mawk | FT | 231 | +0.0188 |
| grep2 | RST | 447 | +0.0189 |
| inetutils2 | RST | 144 | +0.0226 |
| findutils2 | RST | 1,342 | +0.0227 |
| which2 | RST | 65 | +0.0245 |
| sed2 | RST | 595 | +0.0263 |
| coreutils4 | RST | 1,282 | +0.0274 |
| tar2 | RST | 2,068 | +0.0302 |
| diffutils2 | RST | 561 | +0.0333 |
| procps | FT | 143 | +0.0413 |
| entr | FT | 19 | +0.0928 |

## Target ext-call count stratification (§16)

The 0-call group is the negative control: T0 and T1 inputs are identical there, and its Δ is within ±0.002 on XPROJ in every seed (the +0.002 to +0.010 on ID reflects training-noise differences between the two models). The effect concentrates in functions with ≥1 target ext call.

| Regime | Target ext calls | N | T0 F1 | T1 F1 | Δ (mean) | Δ per seed |
|---|---|---:|---:|---:|---:|---|
| ID | 0 | 4,261 | 0.718 | 0.723 | +0.0055 | +0.010 / +0.002 / +0.004 |
| ID | 1 | 1,418 | 0.651 | 0.688 | +0.0371 | +0.038 / +0.033 / +0.040 |
| ID | 2-3 | 940 | 0.711 | 0.743 | +0.0324 | +0.038 / +0.025 / +0.035 |
| ID | 4+ | 687 | 0.807 | 0.834 | +0.0274 | +0.040 / +0.022 / +0.021 |
| XPROJ | 0 | 170,996 | 0.170 | 0.170 | +0.0001 | -0.001 / +0.002 / -0.001 |
| XPROJ | 1 | 52,526 | 0.227 | 0.237 | +0.0095 | +0.010 / +0.013 / +0.005 |
| XPROJ | 2-3 | 29,035 | 0.297 | 0.304 | +0.0075 | +0.006 / +0.010 / +0.006 |
| XPROJ | 4+ | 15,579 | 0.416 | 0.429 | +0.0133 | +0.016 / +0.009 / +0.015 |
| RST | 0 | 21,745 | 0.465 | 0.466 | +0.0005 | +0.005 / -0.000 / -0.003 |
| RST | 1 | 9,931 | 0.577 | 0.585 | +0.0082 | +0.002 / +0.011 / +0.011 |
| RST | 2-3 | 7,591 | 0.644 | 0.652 | +0.0085 | +0.005 / +0.012 / +0.009 |
| RST | 4+ | 5,403 | 0.698 | 0.716 | +0.0174 | +0.016 / +0.017 / +0.019 |
| FT | 0 | 149,251 | 0.127 | 0.127 | +0.0000 | -0.002 / +0.002 / -0.000 |
| FT | 1 | 42,595 | 0.146 | 0.156 | +0.0097 | +0.011 / +0.014 / +0.004 |
| FT | 2-3 | 21,444 | 0.174 | 0.181 | +0.0071 | +0.007 / +0.009 / +0.005 |
| FT | 4+ | 10,176 | 0.265 | 0.277 | +0.0111 | +0.015 / +0.004 / +0.014 |

## Ext-call novelty (§17)

"All calls seen" = every target import also occurs as a target import somewhere in training. Unseen calls are rare in ID (2 functions) and do not produce negative Δ cross-project.

| Regime | Target call vocabulary | N | T0 | T1 | Δ (mean) | Δ per seed |
|---|---|---:|---:|---:|---:|---|
| ID | all_calls_seen_in_train | 3,043 | — | — | +0.0331 | +0.038 / +0.028 / +0.034 |
| ID | some_call_unseen | 2 | — | — | +0.5000 | +0.500 / +0.500 / +0.500 |
| XPROJ | all_calls_seen_in_train | 92,827 | — | — | +0.0092 | +0.009 / +0.012 / +0.007 |
| XPROJ | some_call_unseen | 4,313 | — | — | +0.0147 | +0.025 / +0.004 / +0.015 |
| RST | all_calls_seen_in_train | 21,661 | — | — | +0.0106 | +0.006 / +0.013 / +0.012 |
| RST | some_call_unseen | 1,264 | — | — | +0.0086 | +0.007 / +0.007 / +0.011 |
| FT | all_calls_seen_in_train | 71,166 | — | — | +0.0088 | +0.010 / +0.012 / +0.005 |
| FT | some_call_unseen | 3,049 | — | — | +0.0172 | +0.033 / +0.003 / +0.016 |

## Call-signature collision (§18)

Collision = number of distinct training names whose target functions have exactly the same import set. The CCS mechanism predicts weaker evidence for highly shared signatures (the `malloc`+`memcpy` example). That is what the data show, in both regimes: the gain is largest for signatures shared by ≤9 names and smallest for signatures shared by ≥100 names. However, even the most ambiguous group has a non-negative Δ cross-project in every seed except two RST cells of seed 42 (−0.004, −0.005): ambiguous signatures dilute the signal rather than mislead the model.

| Regime | Distinct training names sharing the exact call set | N | T0 F1 | T1 F1 | Δ (mean) | Δ per seed |
|---|---|---:|---:|---:|---:|---|
| ID | unique_sig(<=1 name) | 843 | 0.738 | 0.799 | +0.0602 | +0.070 / +0.056 / +0.054 |
| ID | 2-9 names | 491 | 0.738 | 0.789 | +0.0507 | +0.055 / +0.035 / +0.062 |
| ID | 10-99 names | 602 | 0.719 | 0.739 | +0.0205 | +0.023 / +0.017 / +0.022 |
| ID | 100+ names | 1,109 | 0.657 | 0.669 | +0.0125 | +0.015 / +0.009 / +0.013 |
| XPROJ | unique_sig(<=1 name) | 27,690 | 0.322 | 0.338 | +0.0152 | +0.017 / +0.014 / +0.014 |
| XPROJ | 2-9 names | 8,554 | 0.351 | 0.369 | +0.0178 | +0.020 / +0.018 / +0.016 |
| XPROJ | 10-99 names | 14,613 | 0.292 | 0.298 | +0.0059 | +0.007 / +0.006 / +0.005 |
| XPROJ | 100+ names | 46,283 | 0.234 | 0.240 | +0.0056 | +0.004 / +0.010 / +0.002 |
| RST | unique_sig(<=1 name) | 7,383 | 0.630 | 0.649 | +0.0187 | +0.017 / +0.019 / +0.020 |
| RST | 2-9 names | 2,777 | 0.667 | 0.692 | +0.0247 | +0.029 / +0.020 / +0.025 |
| RST | 10-99 names | 4,098 | 0.610 | 0.614 | +0.0046 | -0.004 / +0.010 / +0.008 |
| RST | 100+ names | 8,667 | 0.621 | 0.622 | +0.0016 | -0.005 / +0.006 / +0.003 |
| FT | unique_sig(<=1 name) | 20,307 | 0.210 | 0.224 | +0.0140 | +0.018 / +0.013 / +0.012 |
| FT | 2-9 names | 5,777 | 0.199 | 0.214 | +0.0144 | +0.015 / +0.017 / +0.011 |
| FT | 10-99 names | 10,515 | 0.169 | 0.175 | +0.0065 | +0.011 / +0.005 / +0.003 |
| FT | 100+ names | 37,616 | 0.145 | 0.151 | +0.0065 | +0.006 / +0.011 / +0.002 |

## Configuration

- Code commit (analysis and build scripts): `4d2c559b0f`; baseline tag `hydra-v4.5c-final-system`.
- Model: CodeT5+ 220M (222.9M parameters), fine-tuned 3 epochs, 17,033 steps, batch 4 × accumulation 8 (effective 32), bf16, max source 1,280 tokens, max target 24, lr 5e-5, eval every 2,000 steps on 4,000 validation rows, best checkpoint by validation micro F1; greedy decoding; seeds 42 / 123 / 7; full A100s (hz79). Wulver jobs: T1/T0 s42 1357877/1357878, s123 1357870/1357871, s7 1357872/1357873.
- Scorer: `a4_predict.py` metric v2 (canonical sub-token F1), identical to the paper.
- Paired prediction files: Wulver `dh2/results/a4_ccs_{T1,T0}_cg_s{seed}_eval/id_test_preds.tsv`.
- Files here: `CCS_EXTCALL_REPLICATION_RESULTS.json` (per seed, all strata), `pooled.json` (seed-pooled CIs, interactions, per package), `per_seed.csv`, `per_package.csv`, `strata.csv`, `build_report.json`.

## Stage-0 (retained as preliminary only)

Inference-time masking of target imports in the frozen final model lowered FT and RST F1. This shows only that the trained model relies on target ext calls; it neither proves nor disproves the paradox. The retrained T0/T1 comparison above is the evidence.
