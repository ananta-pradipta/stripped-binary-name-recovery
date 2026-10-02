# HyDRA FSE 2027: Zero-Shot Multi-ISA Transfer, Results Export (2026-10-02 03:15 ET)

**Status:** complete. **Not in the paper** (user decision 2026-10-02 03:12 ET: paper reverted to f5d3a50 wording, NJIT c216ff6). Kept as an internal record (`results/archx2/`, `results/experiment_log.md`), not in the anonymous artifact.

## Question

Does the x86-64-trained HyDRA transfer zero-shot to stripped binaries of unseen instruction-set architectures beyond ARM64?

## Protocol (as specified, everything frozen)

- **Packages:** the same ten held-out packages as the ARM64 experiment (mujs 1.3.5, duktape 2.7.0, jimtcl 0.83, BearSSL 0.6, xz 5.4.6, bzip3 1.4.0, cmark 0.31.1, zopfli 1.0.3, darkhttpd 1.16, jo 1.9); absent from LineageBench, all far transfer. Inclusion decided by build success only: every package built for every ISA, none excluded.
- **ISAs:** x86-64 (reference), ARM64 (aarch64-linux-gnu), RISC-V64 (riscv64-linux-gnu), MIPS64 little-endian (mips64el-linux-gnuabi64; Debian's MIPS64 port, so byte order is not an extra variable). ARM32 fallback not needed.
- **Build:** same compiler for every ISA (zig cc = clang 21.1.0, glibc 2.31 target), O0 and O2 (jimtcl ignores CFLAGS, O2 only), same stripping (llvm-strip --strip-all); ground truth from the unstripped build's symbol table; linker-visible names removed as in LineageBench.
- **Pipeline:** Ghidra 11.2.1 headless with identical settings; caller/callee context recipe unchanged; the adopted x86-64 checkpoint; the x86-64 training retrieval index; the paper's router (refit with the paper recipe, reproduces the published test routing 100%). Nothing tuned on any target ISA.
- **Primary comparison:** 7,364 functions present on all four ISAs (same package, program, optimisation level, symbol), 10 packages. Per-ISA paired package bootstrap vs x86-64 (10,000 resamples), not pooled.
- **Jobs:** 1362166/1362167 (x86-64 + ARM64, earlier), 1364584 (RISC-V64 + MIPS64 decompilation, 38 binaries), 1364585 (frozen inference, 16,014 functions), analysis `scripts/archx/multiarch_analyze.py`.

## Main results (package-level F1 unless noted)

| ISA | Functions | HyDRA-G | HyDRA-R | HyDRA | EM (HyDRA) | Function F1 (HyDRA) | To retrieval | Mean s1 | Context available |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| x86-64 (matched) | 7,364 | 0.137 | 0.049 | 0.134 | 1.0% | 0.091 | 9.3% | 0.892 | 70% |
| ARM64 (matched) | 7,364 | 0.138 | 0.046 | 0.135 | 1.1% | 0.092 | 9.3% | 0.892 | 69% |
| RISC-V64 (matched) | 7,364 | 0.120 | 0.035 | 0.118 | 0.8% | 0.082 | 9.1% | 0.893 | 67% |
| MIPS64 (LE) (matched) | 7,364 | 0.047 | 0.025 | 0.047 | 0.2% | 0.037 | 9.4% | 0.892 | 24% |
| x86-64 (raw) | 8,069 | 0.141 | 0.054 | 0.137 | 1.0% | 0.091 | 11.5% | 0.893 | 66% |
| ARM64 (raw) | 7,996 | 0.137 | 0.045 | 0.133 | 1.0% | 0.089 | 11.4% | 0.893 | 65% |
| RISC-V64 (raw) | 8,016 | 0.118 | 0.033 | 0.116 | 0.7% | 0.080 | 9.8% | 0.893 | 63% |
| MIPS64 (LE) (raw) | 7,998 | 0.048 | 0.025 | 0.047 | 0.2% | 0.037 | 10.8% | 0.893 | 24% |

## Paired difference vs x86-64 on the matched set (95% CI) and retention (ISA / x86-64)

| ISA | Δ HyDRA-G | Δ HyDRA-R | Δ HyDRA | Retention G | Retention R | Retention HyDRA |
|---|---|---|---|---:|---:|---:|
| ARM64 | +0.001 [-0.005, +0.006] | -0.003 [-0.007, +0.001] | +0.001 [-0.004, +0.007] | 1.00 | 0.95 | 1.01 |
| RISC-V64 | -0.017 [-0.042, -0.003] | -0.014 [-0.027, -0.004] | -0.015 [-0.040, +0.001] | 0.87 | 0.71 | 0.89 |
| MIPS64 (LE) | -0.090 [-0.132, -0.051] | -0.024 [-0.043, -0.010] | -0.086 [-0.127, -0.049] | 0.35 | 0.51 | 0.35 |

## Agreement with the x86-64 prediction for the same function

| ISA | Same generation prediction | Same retrieval prediction | Same routing decision | Same exact-match outcome |
|---|---:|---:|---:|---:|
| ARM64 | 50.2% | 58.9% | 93.2% | 99.9% |
| RISC-V64 | 24.2% | 33.6% | 89.4% | 99.6% |
| MIPS64 (LE) | 9.3% | 22.3% | 88.3% | 99.2% |

## Seen-name retrieval (matched set)

| ISA | Seen-name functions | Retrieval F1 | Retrieval EM | Mean s1 |
|---|---:|---:|---:|---:|
| x86-64 | 220 | 0.218 | 15.9% | 0.916 |
| ARM64 | 220 | 0.212 | 14.5% | 0.917 |
| RISC-V64 | 220 | 0.131 | 9.6% | 0.907 |
| MIPS64 (LE) | 220 | 0.081 | 5.9% | 0.899 |

## Why the drop: naming evidence in Ghidra's output (all decompiled functions)

| ISA | Functions with a string literal | Functions with a named library call | Caller/callee context available (matched) |
|---|---:|---:|---:|
| x86-64 | 23% | 32% | 70% |
| ARM64 | 23% | 33% | 69% |
| RISC-V64 | 26% | 15% | 67% |
| MIPS64 | 0% | 10% | 24% |

Same source function (`usage` in darkhttpd, O2):
- x86-64 / ARM64: `printf("usage:\t%s /path/to/wwwroot [flags]\n\n", param_1);`
- RISC-V64: `FUN_01009c80("usage:\t%s /path/to/wwwroot [flags]\n\n", param_1);` (string kept, library name lost: PLT stubs unnamed)
- MIPS64: `(*(code *)PTR_printf_0103afe8)(PTR___DT_MIPS_BASE_ADDRESS_0103af50 + 0x28c0, param_1);` (string lost: GOT-relative literal unresolved; calls indirect through the GOT, so no call graph)

## Per-package HyDRA F1 (matched set)

| Package | x86-64 | ARM64 | RISC-V64 | MIPS64 |
|---|---:|---:|---:|---:|
| bearssl | 0.090 | 0.093 | 0.091 | 0.047 |
| bzip3 | 0.060 | 0.054 | 0.057 | 0.032 |
| cmark | 0.123 | 0.115 | 0.115 | 0.050 |
| darkhttpd | 0.262 | 0.268 | 0.143 | 0.083 |
| duktape | 0.091 | 0.092 | 0.077 | 0.025 |
| jimtcl | 0.139 | 0.159 | 0.149 | 0.077 |
| jo | 0.248 | 0.239 | 0.257 | 0.051 |
| mujs | 0.032 | 0.033 | 0.029 | 0.010 |
| xz | 0.091 | 0.084 | 0.070 | 0.059 |
| zopfli | 0.200 | 0.209 | 0.198 | 0.038 |

## Interpretation

- **ARM64:** transfer is unchanged (retention 1.01); the decompiler recovers the same evidence as on x86-64.
- **RISC-V64:** mild loss (HyDRA retention 0.89, CI touches zero); generation and retrieval both drop slightly; library-call names are missing from the decompiled text.
- **MIPS64:** large loss (retention 0.35); generation drops most because strings and the call graph vanish from Ghidra's output; retrieval was already near its floor.
- Outcome C of the instructions (architecture-dependent transfer). The data support "accuracy follows the naming evidence the decompiler recovers", consistent with the paper's central thesis, but **not** "generation is more architecture-stable than retrieval" across ISAs. Changing Ghidra options per ISA after seeing results would violate the protocol and was not done.
- A possible future fix is decompiler-side (resolving MIPS GOT-relative strings and call targets, naming RISC-V PLT stubs) rather than model-side.
