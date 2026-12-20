# HyDRA FSE 2027: Unseen Optimisation (-Os) and Linux ELF -> Windows PE, Results Export (2026-10-02 10:05 ET)

**Status:** complete. **Not in the paper** (pending user decision; recommendation: leave both out). Internal record only (`results/archxOs/`, `results/archxW/`, `results/experiment_log.md`); not in the anonymous artifact.

## Common protocol

- Frozen x86-64-trained HyDRA (adopted checkpoint, x86-64 training retrieval index, paper router recipe; refit reproduces the published routing 100%), identical Ghidra 11.2.1 settings and caller/callee context recipe. Nothing tuned on the target condition.
- Reference: the existing Linux x86-64 **-O2** builds of the held-out far-transfer packages (same as the ARM64 evaluation).
- Primary universe: functions matched between reference and target build (package, program, symbol). Package is the bootstrap unit (10,000 resamples); tie threshold |Δ| < 0.005 fixed before results; Δ = target − reference.
- Evidence audit on the decompiled text of matched functions: share with a string literal, share with a named library call (Ghidra pseudo-operations such as `undefined()`, `swi()`, `CONCAT*` filtered).

## O2 -> -Os (unseen size optimisation)

- **Unseen check:** 848 corpus binaries with GCC-recorded DWARF producer flags contain no -Os/-Oz compile unit (effective levels O0/O1/O2/O3 only); Clang builds do not record flags and are labelled O0-O3.
- **Toolchain note:** zig cc maps -Os and -Oz to the same size mode (byte-identical code, e.g. mujs .text), so only -Os is evaluated. zig strips symbols at -Os, so -Os builds add -g for labels only; -g verified not to change .text at O2/Os/Oz.
- **Packages:** 41 (the 42 held-out packages minus jimtcl, whose build ignores CFLAGS so its -Os binary equals -O2). Build recipes unchanged except the optimisation flag; one retry for build flakiness (bzip3 -Oz, lame -Oz).
- **Jobs:** Ghidra 1365483, inference 1365484, analysis `scripts/archx/shift_analyze.py`.

Raw functions: reference 8,653, target 9,327; matched **8,603** (coverage Jaccard 0.917), 41 packages.

| | HyDRA-G | HyDRA-R | HyDRA | Function F1 (HyDRA) | EM (HyDRA) | To retrieval | Context | Mean s1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference (Linux x86-64 O2) | 0.140 | 0.071 | 0.140 | 0.113 | 1.5% | 13.0% | 76% | 0.905 |
| Target | 0.134 | 0.073 | 0.134 | 0.109 | 1.4% | 12.4% | 74% | 0.899 |

| Paired Δ (target − reference) | HyDRA-G | HyDRA-R | HyDRA |
|---|---|---|---|
| Mean [95% CI] | -0.006 [-0.011, -0.002] | +0.003 [-0.003, +0.007] | -0.006 [-0.011, -0.002] |
| Median / median abs | -0.0030 / 0.0114 | +0.0023 / 0.0068 | -0.0064 / 0.0108 |
| Packages: target better / reference better / ties; within ±0.02 | 9/20/12; 32/41 | 16/6/19; 37/41 | 9/21/11; 34/41 |
| Retention (target / reference) | 0.954 | 1.035 | 0.954 |

**Evidence audit (matched functions):** string literal 30.9% -> 26.1%; named library call 42.9% -> 39.0%; caller/callee context 76% -> 74%.

**Agreement with reference:** same generation F1 87.0%, same routing decision 91.8%, same exact-match outcome 99.6%.

**Per-package HyDRA F1 (matched):**

| Package | Matched fns | Reference | Target | Δ |
|---|---:|---:|---:|---:|
| tinycdb | 31 | 0.216 | 0.173 | -0.043 |
| clzip | 65 | 0.184 | 0.153 | -0.031 |
| cmark | 162 | 0.119 | 0.089 | -0.030 |
| argon2 | 63 | 0.202 | 0.174 | -0.028 |
| md4c | 56 | 0.107 | 0.081 | -0.026 |
| giflib | 69 | 0.114 | 0.093 | -0.021 |
| jsonc | 23 | 0.304 | 0.284 | -0.019 |
| jo | 53 | 0.212 | 0.194 | -0.018 |
| hoedown | 135 | 0.120 | 0.103 | -0.017 |
| duktape | 786 | 0.106 | 0.089 | -0.017 |
| unzip | 95 | 0.109 | 0.092 | -0.016 |
| msmtp | 152 | 0.260 | 0.246 | -0.014 |
| bzip3 | 49 | 0.167 | 0.153 | -0.014 |
| tinyproxy | 182 | 0.181 | 0.168 | -0.013 |
| darkhttpd | 32 | 0.314 | 0.301 | -0.013 |
| mxml | 101 | 0.130 | 0.118 | -0.012 |
| samurai | 93 | 0.100 | 0.090 | -0.011 |
| kilo | 40 | 0.113 | 0.103 | -0.010 |
| figlet | 57 | 0.070 | 0.061 | -0.009 |
| nasm | 525 | 0.128 | 0.119 | -0.008 |
| lame | 436 | 0.124 | 0.117 | -0.006 |
| chibicc | 164 | 0.114 | 0.110 | -0.004 |
| cares | 642 | 0.064 | 0.061 | -0.003 |
| rhash | 327 | 0.160 | 0.157 | -0.003 |
| iperf3 | 345 | 0.125 | 0.123 | -0.002 |
| mtools | 388 | 0.112 | 0.110 | -0.002 |
| xxhash | 102 | 0.148 | 0.146 | -0.002 |
| zopfli | 56 | 0.064 | 0.064 | +0.000 |
| ngircd | 416 | 0.151 | 0.154 | +0.003 |
| brotli | 224 | 0.060 | 0.063 | +0.003 |
| xz | 412 | 0.096 | 0.099 | +0.003 |
| bearssl | 555 | 0.090 | 0.094 | +0.004 |
| tinyscheme | 109 | 0.111 | 0.120 | +0.009 |
| opus | 322 | 0.100 | 0.109 | +0.009 |
| dnsmasq | 418 | 0.096 | 0.106 | +0.010 |
| mujs | 570 | 0.023 | 0.034 | +0.011 |
| monocypher | 122 | 0.164 | 0.175 | +0.011 |
| abduco | 26 | 0.146 | 0.158 | +0.013 |
| tomlc99 | 63 | 0.104 | 0.120 | +0.016 |
| diffstat | 27 | 0.337 | 0.356 | +0.019 |
| traceroute | 110 | 0.110 | 0.131 | +0.021 |

## Linux ELF -> Windows PE (x86-64 fixed)

- **Toolchain:** same clang 21 (zig cc, target x86_64-windows-gnu, MinGW PE/COFF), -O2; labels from DWARF in the unstripped build (removed by llvm-strip); PE exports excluded (analogue of linker-visible names).
- **Pilot gate (before any F1):** mujs, duktape, zopfli, cmark — strings and call-graph coverage comparable to Linux; no MIPS-style evidence collapse -> go.
- **Packages:** all 42 held-out packages attempted under the build-success rule; **20 built** (argon2, brotli, bzip3, c-ares, cmark, diffstat, duktape, giflib, hoedown, json-c, lame, md4c, monocypher, msmtp, mujs, mxml, rhash, tomlc99, xxhash, zopfli); 22 failed (mostly POSIX-only network/terminal tools; also nasm, opus, xz, clzip, figlet, tinyscheme, …). 4,306 functions decompiled.
- **Jobs:** Ghidra 1365485, inference 1365486, analysis `scripts/archx/shift_analyze.py`.

Raw functions: reference 4,197, target 4,286; matched **4,089** (coverage Jaccard 0.931), 20 packages.

| | HyDRA-G | HyDRA-R | HyDRA | Function F1 (HyDRA) | EM (HyDRA) | To retrieval | Context | Mean s1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference (Linux x86-64 O2) | 0.142 | 0.070 | 0.143 | 0.103 | 1.1% | 12.8% | 74% | 0.907 |
| Target | 0.122 | 0.057 | 0.123 | 0.091 | 1.1% | 12.7% | 75% | 0.905 |

| Paired Δ (target − reference) | HyDRA-G | HyDRA-R | HyDRA |
|---|---|---|---|
| Mean [95% CI] | -0.021 [-0.035, -0.009] | -0.013 [-0.021, -0.006] | -0.020 [-0.034, -0.009] |
| Median / median abs | -0.0154 / 0.0154 | -0.0066 / 0.0066 | -0.0125 / 0.0125 |
| Packages: target better / reference better / ties; within ±0.02 | 2/14/4; 14/20 | 0/10/10; 16/20 | 1/13/6; 14/20 |
| Retention (target / reference) | 0.855 | 0.819 | 0.859 |

**Evidence audit (matched functions):** string literal 30.4% -> 29.0%; named library call 35.1% -> 20.9%; caller/callee context 74% -> 75%.

**Agreement with reference:** same generation F1 78.9%, same routing decision 88.9%, same exact-match outcome 99.5%.

**Per-package HyDRA F1 (matched):**

| Package | Matched fns | Reference | Target | Δ |
|---|---:|---:|---:|---:|
| jsonc | 20 | 0.349 | 0.237 | -0.112 |
| monocypher | 121 | 0.160 | 0.090 | -0.070 |
| argon2 | 60 | 0.201 | 0.132 | -0.069 |
| md4c | 53 | 0.094 | 0.066 | -0.028 |
| bzip3 | 44 | 0.148 | 0.126 | -0.022 |
| duktape | 800 | 0.104 | 0.083 | -0.022 |
| zopfli | 53 | 0.048 | 0.031 | -0.017 |
| tomlc99 | 58 | 0.101 | 0.085 | -0.016 |
| giflib | 66 | 0.104 | 0.090 | -0.013 |
| hoedown | 133 | 0.118 | 0.105 | -0.013 |
| cares | 614 | 0.061 | 0.049 | -0.012 |
| rhash | 322 | 0.160 | 0.150 | -0.011 |
| xxhash | 101 | 0.143 | 0.138 | -0.005 |
| mxml | 96 | 0.131 | 0.128 | -0.003 |
| lame | 431 | 0.123 | 0.120 | -0.003 |
| msmtp | 147 | 0.260 | 0.257 | -0.002 |
| mujs | 571 | 0.021 | 0.020 | -0.002 |
| brotli | 219 | 0.054 | 0.056 | +0.002 |
| diffstat | 21 | 0.362 | 0.367 | +0.005 |
| cmark | 159 | 0.115 | 0.128 | +0.012 |

## Interpretation

- **-Os:** small but statistically significant degradation of the routed system (−0.006 [−0.011, −0.002]; 95% retention; 34/41 packages within ±0.02). The loss is in generation and tracks reduced evidence in size-optimised code (fewer strings and named library calls); retrieval is unchanged. Supports at most "retains 95% of package-level F1 under an unseen size-optimisation regime" (outcome B), not "no measurable change".
- **Windows PE:** moderate degradation (−0.020 [−0.034, −0.009]; 86% retention); both heads drop. Strings are preserved, but named library calls fall from 35% to 21% because MinGW links the C runtime and maths library statically, turning calls such as `floor` or `sprintf` into anonymous internal functions. The drop is consistent with frontend evidence loss rather than PE per se (outcome B/C); it does not support a "transfers without change" claim.
- **Recommendation:** keep both out of the paper (user rule: include only if it strengthens the paper). The paper already places binary formats outside the validated scope and makes no unseen-optimisation claim, so it is consistent with these results.
