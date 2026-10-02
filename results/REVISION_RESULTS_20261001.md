# HyDRA FSE 2027: Revision Experiments, Results Export (2026-10-01 21:15 ET)

All numbers are computed with the paper's scorer (`canon` + sub-token `prf`) on the frozen prediction dumps or on the jobs listed. "Package-level F1" is the mean of per-package mean F1, the paper's default. Unless noted, LineageBench test tier = 268,136 functions, 50 packages (FT = far transfer, 27 packages; RST = related-software transfer, 23 packages). CI = 95% package-bootstrap interval (10,000 resamples).

## Summary

| # | Experiment | Status | In paper | Key result |
|---|---|---|---|---|
| E1 | Simple routing baselines | done | RQ3 | Learned router +0.012 [0.007, 0.020] over a validation-tuned similarity threshold |
| E2 | Own-name-in-input exclusion | done | Setup ("Names visible") | HyDRA 0.450 vs SymGen-34B 0.170 / BLens 0.172 after exclusion |
| E3 | Per-package selective naming | done | RQ4 | Top-10% beats package mean in 50/50 packages |
| E4 | Near-duplicate audit | done | §5.2 | Jaccard ≥ 0.8: FT 1.5%, RST 16.5%; excluding them HyDRA 0.458, margin +0.26 |
| E5 | End-to-end runtime | done | RQ6 | 45–111 s per complete binary; 22–35 ms/function model time |
| — | Per-setting bootstrap | done | RQ1 | RST +0.58 [0.49, 0.66]; FT +0.020 [0.001, 0.041] over SymGen-34B |
| — | SymGen convergence | done | Threats | Validation F1 flat at 0.177–0.178 over late checkpoints |
| #2 | Optimisation levels | done | RQ6 | Package-level F1 0.483–0.487 from O0 to O3 |
| #1 | Ghidra BSim baseline | done | Tables 3–4, RQ1 | BSim 0.389; HyDRA +0.08 [0.06, 0.10] |
| #3 | Error taxonomy | done | **no** (user decision) | 44% of errors have no naming evidence in the input; 0.9% are routing errors |
| G1 | ARM64 far transfer + matched x86-64 | done | RQ6, Table 11, contribution 3 | ARM64 − x86-64: +0.001 [−0.004, +0.007] |
| G2 | Held-out compiler (GCC-only training) | done | RQ6, contribution 3 | Routed F1 on Clang unchanged (0.454 → 0.455); retrieval-specific loss +0.015 [0.001, 0.039] |
| — | Checkpoint bundle | done, awaiting host | Data Availability | Reproduces stored embeddings (cos 1.000) and released predictions |

## E1. Simple routing baselines (`router_baselines_E1.json`)

| Selector (fit on validation) | Package F1 | Function F1 | Routed to retrieval |
|---|---:|---:|---:|
| Generation only | 0.403 | 0.214 | 0% |
| Retrieval only | 0.418 | 0.140 | 100% |
| Margin threshold | 0.438 | 0.226 | 13.5% |
| Similarity threshold (τ = 0.9675) | 0.457 | 0.233 | 10.6% |
| Per-binary switch (≥ 19% of functions above τ) | 0.467 | 0.228 | — |
| Logistic regression (weighted, 4 features) | 0.467 | 0.235 | 19.7% |
| Gradient-boosted trees (weighted) | 0.468 | 0.237 | 15.1% |
| **MLP router (adopted)** | **0.470** | **0.237** | 15.1% |
| Oracle | 0.501 | 0.255 | 74.0% |

MLP minus selector (package level): threshold +0.012 [0.007, 0.020]; margin threshold +0.032 [0.020, 0.045]; logistic +0.003 [0.001, 0.005]; GBT +0.002 [0.000, 0.003]; per-binary switch +0.003 [−0.005, +0.013]; generation only +0.067 [0.043, 0.091]; retrieval only +0.051 [0.032, 0.071].

## E2. Functions whose own name is visible in the input (`E2_literal_name_exclusion.json`)

3.1% of LineageBench test functions (9.9% on Punstrip) contain their own canonical name in the model input, typically in an assertion or error string.

| System | All (package F1) | Name not visible | Name visible only |
|---|---:|---:|---:|
| SymGen-34B | 0.194 | 0.170 | 0.534 |
| BLens | 0.175 | 0.172 | 0.199 |
| HyDRA-R | 0.418 | 0.414 | 0.472 |
| HyDRA-G | 0.403 | 0.377 | 0.787 |
| **HyDRA** | **0.470** | **0.450** | 0.790 |

After exclusion, HyDRA minus baseline: SymGen-34B +0.28 [0.19, 0.37], BLens +0.28 [0.22, 0.34]. Visible-name functions carry 25% of the generation head's and 48% of SymGen-34B's exact matches; exact recovery of novel names after exclusion is at most 1.2% for every system.

## E3. Selective naming (`E3_per_package_selective.json`, `focused_revision_stats.json`)

| Coverage (ranked by predicted F1) | 5% | 10% | 20% | 30% | 50% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| All (function F1) | 0.976 | 0.919 | 0.736 | 0.557 | 0.380 | 0.237 |
| FT | 0.660 | 0.534 | 0.362 | — | 0.205 | 0.146 |

ECE: all 0.024 (paper reports 0.03 as the five-seed mean), FT 0.018, RST 0.14 (conservative: predictions below realised F1). Within packages, the top 10% by predicted F1 beat the package mean in 50/50 packages; median package F1 rises 0.153 → 0.436 on FT and 0.917 → 1.000 on RST.

## E4. Near-duplicate audit (`E4_neardup.json`, `neardup_maxjac.tsv`)

MinHash Jaccard over BAP instruction-type 5-grams, test vs. every training function.

| Setting | Median max-Jaccard | ≥ 0.8 | ≥ 0.9 | ≥ 0.95 |
|---|---:|---:|---:|---:|
| FT (223,466 fns) | 0.25 | 1.5% | 0.5% | 0.2% |
| RST (44,670 fns) | 0.42 | 16.5% | 6.8% | 2.8% |

Excluding the 10,779 functions with Jaccard ≥ 0.8: HyDRA 0.458 (FT 0.160, RST 0.807), SymGen-34B 0.193; HyDRA − SymGen +0.26 [0.18, 0.35].

## E5. End-to-end cost (`e5_runtime.jsonl`, one A100, Ghidra with two CPU threads)

| Binary | Functions | Ghidra (s) | End to end (s) | Model ms/function | Peak GPU |
|---|---:|---:|---:|---:|---:|
| cvs O0 | 1,216 | 82.7 | 111.3 | 23.3 | 11.9 GiB |
| lighttpd O2 | 385 | 35.9 | 44.5 | 22.2 | 11.8 GiB |
| nginx118 O2 | 397 | 45.7 | 59.6 | 34.8 | 11.9 GiB |

Retrieval index: 190,133 embeddings, 279 MiB (fp16). Training: 6.5 GPU-hours vs. ≈200 for SymGen-34B.

## Per-setting bootstrap and SymGen convergence

HyDRA minus system, package level: FT vs SymGen-34B +0.020 [0.001, 0.041] (17/27 packages), FT vs BLens +0.138 [0.111, 0.167], FT vs retrieval +0.090 [0.071, 0.111], FT vs generation −0.001 [−0.006, +0.004]; RST vs SymGen-34B +0.576 [0.489, 0.660], RST vs BLens +0.478 [0.408, 0.547], RST vs generation +0.147 [0.120, 0.172], RST vs retrieval +0.005 [−0.017, +0.031].

SymGen-34B (949-function validation sample, package F1): checkpoint 1000 0.178, 1200 0.177, 1400 0.178, final adapter 0.171.

## #2. Optimisation levels (`by_optimisation.json`; 39 packages built at all four levels)

| Level | HyDRA | Retrieval | Generation | SymGen-34B | Functions | Routed to R |
|---|---:|---:|---:|---:|---:|---:|
| O0 | 0.484 | 0.419 | 0.397 | 0.206 | 77,664 | 12.9% |
| O1 | 0.487 | 0.432 | 0.429 | 0.183 | 63,727 | 14.9% |
| O2 | 0.483 | 0.420 | 0.429 | 0.183 | 58,074 | 13.6% |
| O3 | 0.483 | 0.418 | 0.424 | 0.171 | 63,740 | 16.2% |

## #1. Ghidra BSim baseline (`bsim_baseline.json`, `bsim_fn_dump.tsv`; jobs 1361456, 1361479)

BSim signatures (Ghidra 11.2.1, medium_nosize template) for all functions of the 956 training and 610 test stripped binaries; each test function takes the name of the most similar training function by exact search (offline similarity reproduces Ghidra's to < 5e-7). Coverage: 99.7% of training, 99.8% of test functions.

| System | Package F1 | FT | RST | Function F1 | EM |
|---|---:|---:|---:|---:|---:|
| Ghidra BSim | 0.389 | 0.052 | 0.785 | 0.124 | 9.7% |
| HyDRA-R | 0.418 | 0.072 | 0.826 | 0.140 | 10.4% |
| HyDRA-G | 0.403 | 0.163 | 0.684 | 0.214 | 6.1% |
| HyDRA | 0.470 | 0.162 | 0.831 | 0.237 | 11.0% |

HyDRA − BSim +0.080 [0.062, 0.099] (FT +0.110 [0.089, 0.131], RST +0.046 [0.023, 0.072]); HyDRA-R − BSim +0.029 [0.022, 0.036].

## #3. Error taxonomy (not in paper by user decision; `error_taxonomy.json`, `ERROR_TAXONOMY_SAMPLE.md`; job 1361465)

238,543 non-exact predictions out of 268,136. First matching category:

| Category | All | FT | RST |
|---|---:|---:|---:|
| Wrong head chosen (other head exact) | 0.9% | 0.2% | 9.5% |
| Near miss (F1 ≥ 0.5) | 12.0% | 10.7% | 26.5% |
| Partial (0 < F1 < 0.5) | 18.8% | 18.5% | 21.6% |
| Generic prediction | 1.1% | 1.1% | 1.0% |
| No ground-truth sub-token in the input | 44.1% | 46.2% | 20.5% |
| Evidence present but missed | 23.1% | 23.3% | 20.8% |

Substring matching over-counts evidence, so the no-evidence share is a lower bound.

## G1. Unseen architecture: ARM64 far transfer (`results/archx/archx_report.json`; jobs 1362166, 1362167)

Ten C packages absent from all 119 LineageBench packages (mujs, duktape, jimtcl, BearSSL, xz, bzip3, cmark, zopfli, darkhttpd, jo), all FT under LineageBench rules (max family Jaccard 0.03, verbatim-name overlap 0.1–20%). Built for x86-64 and ARM64 with the same compiler (zig cc / clang 21.1), O0 and O2 (jimtcl O2 only): 38 stripped binaries, 16,065 functions. **Zero-shot:** the adopted x86-64-trained checkpoint, x86-64 retrieval index and router, unchanged (router refit reproduces the published test routing 100%).

| Test set | Functions | HyDRA-G | HyDRA-R | HyDRA | EM | To retrieval | Context available |
|---|---:|---:|---:|---:|---:|---:|---:|
| LineageBench FT (x86-64) | 223,466 | 0.163 | 0.071 | 0.162 | 1.9% | 7.5% | — |
| Held-out packages, x86-64 | 8,069 | 0.141 | 0.054 | 0.137 | 1.0% | 11.5% | 66% |
| Held-out packages, ARM64 | 7,996 | 0.137 | 0.046 | 0.133 | 1.0% | 11.4% | 65% |

Paired, 7,376 identical source functions, ARM64 − x86-64 (package level): HyDRA +0.001 [−0.004, +0.007]; generation +0.001 [−0.005, +0.006]; retrieval −0.003 [−0.007, +0.001]; 88% of functions get identical generation F1. Seen names (≈250 functions): retrieval EM 23.3% → 13.6%, F1 0.283 → 0.199. Name categories: seen 3%, novel-known 32%, novel-OOV 65%.

## G2. Held-out compiler (`results/archx/heldout_compiler.json`; jobs 1362144, 1364116)

HyDRA retrained with the adopted recipe on GCC-only training data (151,803 functions; all 38,333 Clang functions removed; validation already GCC-only); GCC-only retrieval index; router refit with the paper recipe. Single seed.

| Test set | Model | HyDRA | Generation | Retrieval | Routed to R |
|---|---|---:|---:|---:|---:|
| Clang test (19,342 fns, 9 pkgs) | Full (GCC + Clang) | 0.454 | 0.385 | 0.419 | 28.0% |
| | **GCC-only** | **0.455** | 0.388 | 0.411 | 27.5% |
| GCC builds, same 9 pkgs (12,904 fns) | Full | 0.449 | 0.382 | 0.371 | 37.1% |
| | GCC-only | 0.440 | 0.377 | 0.377 | 37.3% |
| All GCC test (248,794 fns, 50 pkgs) | Full | 0.467 | 0.402 | 0.412 | 14.1% |
| | GCC-only | 0.452 | 0.361 | 0.400 | 15.0% |

Extra drop on Clang beyond the drop on GCC builds of the same package (difference-in-differences, 9 packages): generation −0.008 [−0.020, +0.002]; **retrieval +0.015 [0.001, 0.039]**; HyDRA −0.010 [−0.023, +0.001]. Overall declines on GCC reflect the 20% smaller training set.

## Checkpoint bundle (`~/hydra_checkpoints_release/`, 2.6 GB)

`hydra_lineagebench/` (model 854 MB + 190,133-row index + row-to-name table) and `hydra_punstrip/` (model + 378,060-row index), README, SHA256SUMS. Verified: re-embedding 16 test functions per benchmark reproduces the stored embeddings (cosine 1.000); greedy decoding reproduces the released generation predictions for all 16; no local paths or usernames in configs, tokenizers or safetensors metadata. Awaiting an anonymous host (OSF in maintenance).

## Where things are

- Paper: [anonymised] `main` 6565b02 (`paper_fse.tex`), main text ends ≈ 17.5 pages.
- Code/results: GitHub `main` (private); anonymous artifact `fse-anon` 95c23d3d (4open update pending).
- Every number above is also in `results/experiment_log.md` with its job ID.
