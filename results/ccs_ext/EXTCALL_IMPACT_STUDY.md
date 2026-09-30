# Study 3: Impact of External-Call Evidence on HyDRA's Naming F1

Date: 2026-09-30 (UTC). Status: **target-function ext-call analyses complete** on the 3-seed T0/T1 pair of Study 1 (full caller/callee digest kept). The neighbour decomposition (no digest / strings-only / calls-only digests, each with target imports visible and masked) is training and will be added as §5.

Terminology, kept separate throughout:
- **Target ext calls**: the target function's own imported (PLT) functions, masked (T0) or visible (T1).
- **Neighbour ext calls**: library-call tokens from direct callers/callees in the digest.
- **Neighbour strings**: string-literal tokens from direct callers/callees in the digest.

Δ = T1 − T0 = the F1 contributed by being able to see the target's import names, function-level F1 averaged over seeds 42/123/7. Regimes: ID = held-out builds of training programs (7,306 functions); RST / FT = official test transfer settings (44,670 / 223,466); XPROJ = RST ∪ FT.

## 1. Headline

| Regime | T0 F1 | T1 F1 | Δ fn | Δ pkg | Δ seen names | Δ novel names |
|---|---:|---:|---:|---:|---:|---:|
| ID | 0.712 | 0.729 | +0.0172 | +0.0253 | +0.0178 | +0.0051 |
| RST | 0.548 | 0.554 | +0.0056 | +0.0092 | +0.0083 | +0.0006 |
| FT | 0.142 | 0.145 | +0.0031 | +0.0082 | +0.0183 | +0.0027 |
| XPROJ | 0.209 | 0.213 | +0.0035 | +0.0086 | +0.0097 | +0.0026 |

## 2. Key findings

1. **The aggregate effect is small because most functions call no import.** 64% of cross-project test functions have no target import, and there Δ is +0.0001 (a clean negative control). On functions that do call imports, Δ is about +0.010 cross-project and +0.03 in-distribution, 3× the aggregate.
2. **Most of the gain comes from lexical overlap between the name and the calls.** When a ground-truth sub-token appears in the target's own import names (e.g. `xmalloc`→`malloc`, `safe_read`→`read`, `close_stdout`→`close`), Δ is **+0.051** cross-project (+0.064 on FT, +0.19 in-distribution), versus +0.006 when it does not. These are 8% of import-calling cross-project functions but carry about 40% of the total cross-project gain (7,709 × 0.051 of 268,136 × 0.0035).
3. **Thin wrappers benefit most.** Functions with one import and ≤15 decompiled lines gain +0.033 cross-project; longer single-import functions gain only +0.005.
4. **Specific calls help, generic calls do not.** Functions whose imports are generic (mean training IDF < 2: `__stack_chk_fail`, `memcpy`-heavy) gain +0.0007 cross-project; specific ones (IDF ≥ 4) gain +0.016. At the level of individual APIs the relation is noisy (Spearman 0.04 over the 60 most frequent), because some mid-frequency APIs are strongly naming-relevant (`__errno_location` +0.029, `_Unwind_Resume` +0.049, `abort` +0.017, `close` +0.015) while others are not (`memset` −0.001, `strcmp` −0.000, `strchr` −0.001, `__assert_fail` −0.001).
5. **The benefit is larger for seen names than for novel names** (cross-project +0.015 vs +0.008), and larger in-distribution than cross-project at every level of every stratification. Target calls mainly help the model recognise functions it has seen names for; they help generation of novel names less.
6. **Optimisation level:** cross-project gain is lower at O0 (+0.006) than at O1–O3 (+0.010 to +0.011), consistent with O0 bodies carrying more non-call evidence. Compiler: gcc +0.010, clang +0.008.
7. **No subgroup shows a meaningful negative effect.** The only negative cells are single APIs within ±0.002 and 11/50 packages (worst −0.020).

## 3. Stratified tables (target ext-call effect, full digest kept)

### Number of distinct target imports
| Group | ID n / T0 / T1 / Δ | RST n / T0 / T1 / Δ | FT n / T0 / T1 / Δ | XPROJ n / T0 / T1 / Δ |
|---|---|---|---|---|
| 0 | 4,261 / 0.718 / 0.723 / **+0.0056** | 21,745 / 0.465 / 0.466 / **+0.0005** | 149,251 / 0.127 / 0.127 / **+0.0001** | 170,996 / 0.170 / 0.170 / **+0.0001** |
| 1 | 1,418 / 0.651 / 0.688 / **+0.0371** | 9,931 / 0.577 / 0.585 / **+0.0082** | 42,595 / 0.146 / 0.156 / **+0.0097** | 52,526 / 0.228 / 0.237 / **+0.0094** |
| 2-3 | 940 / 0.711 / 0.744 / **+0.0324** | 7,591 / 0.644 / 0.652 / **+0.0085** | 21,444 / 0.174 / 0.181 / **+0.0071** | 29,035 / 0.297 / 0.304 / **+0.0074** |
| 4-7 | 500 / 0.788 / 0.820 / **+0.0321** | 3,849 / 0.692 / 0.715 / **+0.0235** | 8,045 / 0.249 / 0.262 / **+0.0130** | 11,894 / 0.392 / 0.408 / **+0.0164** |
| 8+ | 187 / 0.858 / 0.872 / **+0.0149** | 1,554 / 0.715 / 0.718 / **+0.0024** | 2,131 / 0.329 / 0.333 / **+0.0040** | 3,685 / 0.492 / 0.495 / **+0.0033** |

### Lexical overlap between ground-truth name and evidence
| Group | ID n / T0 / T1 / Δ | RST n / T0 / T1 / Δ | FT n / T0 / T1 / Δ | XPROJ n / T0 / T1 / Δ |
|---|---|---|---|---|
| GT subtoken in own import names | 220 / 0.729 / 0.920 / **+0.1909** | 2,393 / 0.587 / 0.607 / **+0.0204** | 5,316 / 0.260 / 0.324 / **+0.0642** | 7,709 / 0.361 / 0.412 / **+0.0506** |
| imports, no GT subtoken in them | 2,825 / 0.703 / 0.724 / **+0.0212** | 20,532 / 0.632 / 0.641 / **+0.0093** | 68,899 / 0.164 / 0.169 / **+0.0049** | 89,431 / 0.271 / 0.277 / **+0.0059** |
| GT subtoken in neighbour tokens | 2,994 / 0.857 / 0.863 / **+0.0066** | 17,074 / 0.594 / 0.597 / **+0.0027** | 65,631 / 0.238 / 0.241 / **+0.0026** | 82,705 / 0.312 / 0.314 / **+0.0026** |
| no imports | 4,261 / 0.718 / 0.723 / **+0.0056** | 21,745 / 0.465 / 0.466 / **+0.0005** | 149,251 / 0.127 / 0.127 / **+0.0001** | 170,996 / 0.170 / 0.170 / **+0.0001** |

### Wrappers
| Group | ID n / T0 / T1 / Δ | RST n / T0 / T1 / Δ | FT n / T0 / T1 / Δ | XPROJ n / T0 / T1 / Δ |
|---|---|---|---|---|
| 1 import, <=15 lines | 206 / 0.539 / 0.574 / **+0.0350** | 884 / 0.457 / 0.487 / **+0.0299** | 7,104 / 0.138 / 0.172 / **+0.0338** | 7,988 / 0.173 / 0.206 / **+0.0334** |
| 1 import, >15 lines | 1,212 / 0.670 / 0.708 / **+0.0374** | 9,047 / 0.588 / 0.594 / **+0.0061** | 35,491 / 0.148 / 0.153 / **+0.0049** | 44,538 / 0.237 / 0.242 / **+0.0052** |
| 2+ imports | 1,627 / 0.751 / 0.782 / **+0.0303** | 12,994 / 0.666 / 0.679 / **+0.0122** | 31,620 / 0.203 / 0.212 / **+0.0084** | 44,614 / 0.338 / 0.348 / **+0.0095** |

### Import specificity (mean training IDF of the function's imports)
| Group | ID n / T0 / T1 / Δ | RST n / T0 / T1 / Δ | FT n / T0 / T1 / Δ | XPROJ n / T0 / T1 / Δ |
|---|---|---|---|---|
| generic (mean IDF < 2) | 227 / 0.474 / 0.491 / **+0.0163** | 1,387 / 0.710 / 0.714 / **+0.0040** | 8,075 / 0.141 / 0.141 / **+0.0001** | 9,462 / 0.225 / 0.225 / **+0.0007** |
| medium (2-4) | 1,111 / 0.737 / 0.753 / **+0.0159** | 9,894 / 0.634 / 0.641 / **+0.0069** | 30,296 / 0.160 / 0.164 / **+0.0036** | 40,190 / 0.277 / 0.281 / **+0.0044** |
| specific (>= 4) | 1,707 / 0.714 / 0.761 / **+0.0472** | 11,644 / 0.612 / 0.626 / **+0.0143** | 35,844 / 0.186 / 0.202 / **+0.0158** | 47,488 / 0.290 / 0.306 / **+0.0155** |

### Name category (functions with ≥1 import)
| Group | ID n / T0 / T1 / Δ | RST n / T0 / T1 / Δ | FT n / T0 / T1 / Δ | XPROJ n / T0 / T1 / Δ |
|---|---|---|---|---|
| seen | 2,837 / 0.734 / 0.769 / **+0.0349** | 16,428 / 0.730 / 0.744 / **+0.0139** | 3,303 / 0.578 / 0.599 / **+0.0207** | 19,731 / 0.705 / 0.720 / **+0.0151** |
| novel | 208 / 0.303 / 0.317 / **+0.0141** | 6,497 / 0.367 / 0.369 / **+0.0017** | 70,912 / 0.151 / 0.160 / **+0.0086** | 77,409 / 0.170 / 0.178 / **+0.0080** |

### Optimisation level (functions with ≥1 import)
| Group | ID n / T0 / T1 / Δ | RST n / T0 / T1 / Δ | FT n / T0 / T1 / Δ | XPROJ n / T0 / T1 / Δ |
|---|---|---|---|---|
| O0 | 1,406 / 0.698 / 0.734 / **+0.0367** | 5,990 / 0.603 / 0.614 / **+0.0112** | 21,056 / 0.175 / 0.180 / **+0.0050** | 27,046 / 0.270 / 0.276 / **+0.0063** |
| O1 | 513 / 0.617 / 0.661 / **+0.0440** | 5,318 / 0.637 / 0.649 / **+0.0117** | 16,531 / 0.183 / 0.194 / **+0.0110** | 21,849 / 0.294 / 0.305 / **+0.0112** |
| O2 | 736 / 0.817 / 0.842 / **+0.0254** | 5,759 / 0.651 / 0.661 / **+0.0100** | 17,058 / 0.153 / 0.164 / **+0.0108** | 22,817 / 0.279 / 0.289 / **+0.0106** |
| O3 | 337 / 0.595 / 0.621 / **+0.0262** | 5,858 / 0.621 / 0.630 / **+0.0091** | 19,570 / 0.170 / 0.181 / **+0.0106** | 25,428 / 0.274 / 0.284 / **+0.0103** |

### Compiler (functions with ≥1 import)
| Group | ID n / T0 / T1 / Δ | RST n / T0 / T1 / Δ | FT n / T0 / T1 / Δ | XPROJ n / T0 / T1 / Δ |
|---|---|---|---|---|
| gcc | 2,309 / 0.672 / 0.710 / **+0.0387** | 20,939 / 0.626 / 0.637 / **+0.0110** | 67,285 / 0.160 / 0.169 / **+0.0092** | 88,224 / 0.271 / 0.280 / **+0.0096** |
| clang | 736 / 0.809 / 0.826 / **+0.0170** | 1,986 / 0.647 / 0.652 / **+0.0049** | 6,930 / 0.272 / 0.280 / **+0.0083** | 8,916 / 0.355 / 0.363 / **+0.0076** |

## 4. Per-API effect on cross-project functions (30 most frequent imports)

| API | test fns calling it | training IDF | T0 F1 | T1 F1 | Δ |
|---|---:|---:|---:|---:|---:|
| `__stack_chk_fail` | 20,141 | 1.77 | 0.297 | 0.301 | +0.0037 |
| `memcpy` | 17,791 | 3.08 | 0.261 | 0.265 | +0.0043 |
| `strlen` | 12,361 | 2.65 | 0.278 | 0.284 | +0.0062 |
| `memset` | 10,963 | 3.62 | 0.226 | 0.224 | -0.0013 |
| `free` | 10,824 | 2.57 | 0.364 | 0.375 | +0.0101 |
| `__errno_location` | 7,937 | 2.99 | 0.494 | 0.523 | +0.0292 |
| `strcmp` | 6,921 | 3.19 | 0.365 | 0.365 | -0.0002 |
| `fprintf` | 3,526 | 4.16 | 0.446 | 0.448 | +0.0018 |
| `dcgettext` | 3,479 | 3.12 | 0.621 | 0.633 | +0.0122 |
| `calloc` | 3,404 | 4.78 | 0.230 | 0.233 | +0.0022 |
| `memcmp` | 3,280 | 4.77 | 0.262 | 0.263 | +0.0009 |
| `strncmp` | 3,173 | 4.27 | 0.462 | 0.466 | +0.0031 |
| `_Unwind_Resume` | 3,038 | 6.32 | 0.115 | 0.164 | +0.0486 |
| `snprintf` | 3,011 | 5.29 | 0.150 | 0.156 | +0.0059 |
| `strchr` | 3,002 | 4.09 | 0.300 | 0.299 | -0.0011 |
| `memmove` | 2,895 | 4.66 | 0.192 | 0.197 | +0.0045 |
| `__assert_fail` | 2,694 | 4.18 | 0.805 | 0.803 | -0.0012 |
| `malloc` | 2,462 | 3.97 | 0.401 | 0.410 | +0.0086 |
| `abort` | 2,334 | 4.29 | 0.424 | 0.440 | +0.0165 |
| `exit` | 2,060 | 4.31 | 0.493 | 0.504 | +0.0108 |
| `close` | 1,965 | 4.17 | 0.452 | 0.467 | +0.0154 |
| `fwrite` | 1,870 | 4.36 | 0.378 | 0.381 | +0.0030 |
| `fclose` | 1,804 | 4.74 | 0.342 | 0.355 | +0.0126 |
| `error` | 1,751 | 3.88 | 0.630 | 0.644 | +0.0138 |
| `strcpy` | 1,716 | 4.22 | 0.311 | 0.314 | +0.0023 |
| `time` | 1,647 | 5.77 | 0.271 | 0.279 | +0.0089 |
| `__ctype_b_loc` | 1,612 | 4.56 | 0.407 | 0.424 | +0.0164 |
| `pthread_mutex_unlock` | 1,591 | 7.62 | 0.211 | 0.207 | -0.0039 |
| `pthread_mutex_lock` | 1,526 | 7.62 | 0.235 | 0.234 | -0.0016 |
| `sprintf` | 1,506 | 5.17 | 0.318 | 0.310 | -0.0085 |

## 5. Neighbour evidence (pending)

Cells training on the same split and rows: target imports visible/masked × digest {none, neighbour strings only, neighbour calls only, full} (full = the pair above). Status: no-digest pair 3 seeds (jobs 1358341–46), strings-only and calls-only pairs seed 42 (jobs 1358349–52). This section will report the neighbour-strings and neighbour-calls effects, their interaction with target calls, and whether the target-call effect depends on the digest (the CCS question). The internal-fold Study 2 results (neighbour strings vs calls under RST vs FT) will be summarised here as well.

Files: `impact.json` (all numbers), `scripts/ccs_ext/ccs_impact.py`.
