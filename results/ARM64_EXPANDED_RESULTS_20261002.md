# HyDRA FSE 2027: Expanded Zero-Shot ARM64 Evaluation, Results Export (2026-10-02 08:45 ET)

**Status:** complete; **in the paper** (Table 11, RQ6, contribution 3, Conclusion, Limitations; NJIT 3d749cb). Artifact: anonymous branch commit 68a54d27.

## Design

- **Question:** does the x86-64-trained HyDRA transfer zero-shot to ARM64 across a broad, independently selected set of held-out packages?
- **Cohort A:** the original 10 packages (mujs, duktape, jimtcl, BearSSL, xz, bzip3, cmark, zopfli, darkhttpd, jo).
- **Cohort B:** 32 new packages selected under eligibility rules written before any build or inference (`scripts/archx/cohortB/ELIGIBILITY_RULES.md`): absent from LineageBench and Cohort A; far transfer under the LineageBench rules (computed before inference); builds for x86-64 and ARM64 at O0 and O2 with the same compiler; >= 20 protocol functions; Ghidra decompiles both. Inclusion never depended on HyDRA's accuracy.
- **Selection funnel (Cohort B):** 47 candidates in 18 domains -> 1 bad source archive (tre) -> 9 build failures (civetweb, flac, libconfig, mosquitto, socat, unqlite; cabextract, dosfstools, yasm partial after one retry) -> 2 below 20 functions (dtach, yajl) -> 1 related-software transfer (oniguruma: 76.9% verbatim names, vendored in jq) -> **32 packages**, 128 binaries, 30,856 functions.
- **Cohort B packages:** abduco, argon2, brotli, c-ares, chibicc, clzip, diffstat, dnsmasq, figlet, giflib, hoedown, iperf3, json-c, kilo, lame, md4c, monocypher, msmtp, mtools, mxml, nasm, ngircd, opus, rhash, samurai, tinycdb, tinyproxy, tinyscheme, tomlc99, traceroute, unzip, xxhash.
- **Build:** zig cc (clang 21.1.0), glibc 2.31 target, x86_64-linux-gnu and aarch64-linux-gnu, O0 and O2, llvm-strip --strip-all; ground truth from the unstripped .symtab; linker-visible names removed.
- **Frozen system:** adopted checkpoint, x86-64 training retrieval index, paper router recipe (refit reproduces the published routing 100%), Ghidra 11.2.1 with identical settings. No ARM64 data used for training, index, routing or thresholds.
- **Analysis:** functions matched across x86-64 and ARM64 (package, program, opt, symbol); package is the bootstrap unit (10,000 resamples); Δ = ARM64 − x86-64; tie threshold |Δ| < 0.005 fixed before results.
- **Jobs:** 1362166/1362167 (Cohort A), 1364654 (Cohort B decompilation), 1364655 (Cohort B inference); `scripts/archx/arm64_cohorts_analyze.py`.

## Main result (package-level F1, matched functions)

| Set | Packages | Matched functions | HyDRA-G x86 / ARM | HyDRA-R x86 / ARM | HyDRA x86 / ARM | Δ HyDRA [95% CI] | Δ HyDRA-G | Δ HyDRA-R |
|---|---:|---:|---|---|---|---|---|---|
| Cohort A (original) | 10 | 7,376 | 0.137 / 0.138 | 0.049 / 0.046 | 0.134 / 0.135 | +0.001 [-0.004, +0.007] | +0.001 [-0.005, +0.006] | -0.003 [-0.007, +0.001] |
| Cohort B (new) | 32 | 14,596 | 0.137 / 0.137 | 0.063 / 0.060 | 0.142 / 0.141 | -0.001 [-0.005, +0.003] | -0.000 [-0.004, +0.004] | -0.003 [-0.005, -0.001] |
| All 42 | 42 | 21,972 | 0.137 / 0.137 | 0.060 / 0.057 | 0.140 / 0.139 | -0.001 [-0.004, +0.002] | -0.000 [-0.003, +0.003] | -0.003 [-0.005, -0.001] |

## Package-level consistency (HyDRA)

| Set | Median Δ | IQR of Δ | Median abs Δ | ARM64 better | x86-64 better | Ties | Within ±0.02 |
|---|---:|---|---:|---:|---:|---:|---:|
| Cohort A | +0.0008 | [-0.0067, +0.0055] | 0.0066 | 3 | 4 | 3 | 9/10 |
| Cohort B | -0.0026 | [-0.0045, +0.0027] | 0.0042 | 6 | 8 | 18 | 30/32 |
| All 42 | -0.0014 | [-0.0057, +0.0031] | 0.0047 | 9 | 12 | 21 | 39/42 |

## Secondary metrics and agreement with x86-64

| Set | Function F1 x86 / ARM | EM x86 / ARM | To retrieval x86 / ARM | Context x86 / ARM | Same gen. F1 | Same gen. prediction | Same retrieval prediction | Same routing | Same EM outcome | Seen-name retrieval EM x86 / ARM |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| Cohort A | 0.091 / 0.092 | 1.0% / 1.0% | 9.3% / 9.3% | 69% / 69% | 88.1% | 50.2% | 58.9% | 93.2% | 99.9% | 15.9% / 14.5% (n=220) |
| Cohort B | 0.129 / 0.128 | 2.5% / 2.5% | 11.9% / 11.5% | 73% / 72% | 87.7% | 51.5% | 55.9% | 91.5% | 99.6% | 17.5% / 16.8% (n=828) |
| All 42 | 0.117 / 0.116 | 2.0% / 2.0% | 11.1% / 10.8% | 72% / 71% | 87.8% | 51.0% | 56.9% | 92.1% | 99.7% | 17.2% / 16.3% (n=1048) |

## Per-package HyDRA F1 (matched functions)

| Package | Cohort | Matched fns | HyDRA x86-64 | HyDRA ARM64 | Δ |
|---|---|---:|---:|---:|---:|
| abduco | B | 75 | 0.225 | 0.264 | +0.040 |
| argon2 | B | 144 | 0.206 | 0.200 | -0.006 |
| bearssl | A | 1,310 | 0.090 | 0.093 | +0.003 |
| brotli | B | 637 | 0.058 | 0.054 | -0.004 |
| bzip3 | A | 247 | 0.060 | 0.054 | -0.006 |
| cares | B | 1,540 | 0.065 | 0.063 | -0.002 |
| chibicc | B | 465 | 0.110 | 0.115 | +0.006 |
| clzip | B | 291 | 0.152 | 0.148 | -0.003 |
| cmark | A | 427 | 0.123 | 0.115 | -0.008 |
| darkhttpd | A | 108 | 0.262 | 0.268 | +0.006 |
| diffstat | B | 104 | 0.226 | 0.209 | -0.017 |
| dnsmasq | B | 938 | 0.097 | 0.097 | -0.001 |
| duktape | A | 2,235 | 0.091 | 0.091 | +0.001 |
| figlet | B | 124 | 0.081 | 0.077 | -0.004 |
| giflib | B | 146 | 0.110 | 0.110 | -0.001 |
| hoedown | B | 317 | 0.177 | 0.165 | -0.012 |
| iperf3 | B | 727 | 0.128 | 0.130 | +0.002 |
| jimtcl | A | 397 | 0.139 | 0.159 | +0.020 |
| jo | A | 137 | 0.247 | 0.239 | -0.008 |
| jsonc | B | 89 | 0.243 | 0.238 | -0.005 |
| kilo | B | 78 | 0.096 | 0.092 | -0.004 |
| lame | B | 1,104 | 0.177 | 0.181 | +0.004 |
| md4c | B | 207 | 0.084 | 0.077 | -0.006 |
| monocypher | B | 313 | 0.198 | 0.198 | +0.000 |
| msmtp | B | 312 | 0.272 | 0.269 | -0.003 |
| mtools | B | 975 | 0.125 | 0.121 | -0.004 |
| mujs | A | 1,329 | 0.032 | 0.033 | +0.001 |
| mxml | B | 206 | 0.134 | 0.128 | -0.006 |
| nasm | B | 1,433 | 0.118 | 0.118 | +0.000 |
| ngircd | B | 963 | 0.156 | 0.160 | +0.003 |
| opus | B | 744 | 0.106 | 0.102 | -0.004 |
| rhash | B | 743 | 0.154 | 0.154 | -0.001 |
| samurai | B | 230 | 0.075 | 0.077 | +0.001 |
| tinycdb | B | 76 | 0.148 | 0.122 | -0.026 |
| tinyproxy | B | 422 | 0.192 | 0.198 | +0.006 |
| tinyscheme | B | 283 | 0.110 | 0.117 | +0.007 |
| tomlc99 | B | 153 | 0.120 | 0.127 | +0.007 |
| traceroute | B | 240 | 0.110 | 0.121 | +0.010 |
| unzip | B | 216 | 0.105 | 0.102 | -0.003 |
| xxhash | B | 301 | 0.185 | 0.171 | -0.014 |
| xz | A | 1,018 | 0.090 | 0.084 | -0.007 |
| zopfli | A | 168 | 0.200 | 0.209 | +0.009 |

Scatter plot (x86-64 vs ARM64 package F1, one point per package): `results/archxB/arm64_package_scatter.pdf`.

## Far-transfer check before inference (Cohort B candidates that built)

| Package | Max family Jaccard | Verbatim-name % | Setting |
|---|---:|---:|---|
| abduco | 0.031 | 14.5 | FT |
| argon2 | 0.021 | 45.6 | FT |
| brotli | 0.004 | 0.6 | FT |
| cares | 0.003 | 1.5 | FT |
| chibicc | 0.006 | 8.6 | FT |
| clzip | 0.053 | 11.2 | FT |
| diffstat | 0.033 | 18.0 | FT |
| dnsmasq | 0.004 | 4.8 | FT |
| figlet | 0.026 | 15.2 | FT |
| giflib | 0.012 | 2.0 | FT |
| hoedown | 0.011 | 5.0 | FT |
| iperf3 | 0.005 | 3.6 | FT |
| jsonc | 0.013 | 3.3 | FT |
| kilo | 0.019 | 6.3 | FT |
| lame | 0.004 | 1.7 | FT |
| md4c | 0.016 | 3.8 | FT |
| monocypher | 0.007 | 11.6 | FT |
| msmtp | 0.028 | 22.4 | FT |
| mtools | 0.007 | 10.5 | FT |
| mxml | 0.010 | 1.4 | FT |
| nasm | 0.004 | 4.1 | FT |
| ngircd | 0.003 | 1.1 | FT |
| oniguruma | 0.273 | 76.9 | RST (excluded) |
| opus | 0.004 | 0.7 | FT |
| rhash | 0.005 | 2.9 | FT |
| samurai | 0.022 | 13.4 | FT |
| tinycdb | 0.016 | 16.9 | FT |
| tinyproxy | 0.010 | 10.6 | FT |
| tinyscheme | 0.007 | 8.5 | FT |
| tomlc99 | 0.011 | 9.1 | FT |
| traceroute | 0.009 | 5.8 | FT |
| unzip | 0.050 | 21.0 | FT |
| xxhash | 0.031 | 6.1 | FT |

## Interpretation

- Cohort B independently reproduces Cohort A: no measurable ARM64 effect on the routed system (−0.001 [−0.005, +0.003] vs +0.001 [−0.004, +0.007]); over all 42 packages −0.001 [−0.004, +0.002], with 39/42 packages within ±0.02.
- Generation is architecture-stable (Δ −0.000 [−0.003, +0.003]); retrieval is the only component that moves, slightly (−0.003 [−0.005, −0.001]), consistent with retrieval depending on implementation similarity.
- Supported claim: HyDRA transfers zero-shot from x86-64 training to ARM64 across 42 held-out packages without architecture-specific retraining, index reconstruction, routing adaptation or calibration. Not claimed: other ISAs (internal RISC-V64/MIPS64 run shows decompiler-dependent losses; kept out of the paper by user decision).
