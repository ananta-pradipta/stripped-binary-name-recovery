# HyDRA: Hybrid Retrieval and Generation with Adaptive Routing for Function Name Recovery in Stripped Binaries

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5](https://img.shields.io/badge/pytorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![Ghidra 11](https://img.shields.io/badge/Ghidra-11.2.1-green.svg)](https://ghidra-sre.org/)
[![CodeT5+ 220M](https://img.shields.io/badge/backbone-CodeT5%2B%20220M-orange.svg)](https://huggingface.co/Salesforce/codet5p-220m)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5](https://img.shields.io/badge/pytorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![Ghidra 11](https://img.shields.io/badge/Ghidra-11.3-green.svg)](https://ghidra-sre.org/)
[![CodeT5+ 220M](https://img.shields.io/badge/backbone-CodeT5%2B%20220M-orange.svg)](https://huggingface.co/Salesforce/codet5p-220m)

---

## Abstract

HyDRA recovers function names from stripped x86-64 binaries with **one fine-tuned 220M-parameter code language model serving two heads**. Function name recovery faces two transfer settings at once: *reused code* (library routines, versions, forks) whose name already exists somewhere, and *genuinely new code* whose name must be composed from evidence. The model's decoder is the **generation head** (composes names), its mean-pooled encoder states drive the **retrieval head** (copies the name of the most similar training function), and a **learned per-function router** picks the head from four confidence features. Every prediction carries a **calibrated abstention score** so an analyst can apply only the names above a chosen confidence. Each function is presented as its masked Ghidra decompilation plus a **caller/callee context**: string literals and library-call identifiers of its direct callers and callees in the call graph.

Because published evaluations of this task leak (on a 300K-function corpus split at the binary level, 89.5% of test functions are token-identical to a training function and 97% of test names occur in training), the repository also releases **LineageBench**, a lineage-aware evaluation protocol that uses package families to build two explicit transfer settings (far transfer, where no member of the package's family is in training, and related-software transfer, where related software is intentionally kept in training), deduplicates test bodies against training, excludes linker-visible names, and reports by transfer setting and name category, and applies it to the public **Punstrip** benchmark.

**Key results (220M parameters):**
- **LineageBench test tier (268,136 functions covered by every system, 50 held-out packages):** 0.470 package-level / 0.237 function-level sub-token F1, vs. SymGen-34B 0.194 / 0.144 and BLens 0.175 / 0.060 trained on the same data, and Ghidra BSim over the same training binaries 0.389 / 0.124 (HyDRA +0.08 package-level, 95% CI [0.06, 0.10]).
  - **Far transfer (FT, 27 packages):** 0.162 package-level / 0.145 function-level F1 (SymGen-34B 0.142 / 0.118, BLens 0.024 / 0.014)
  - **Related-software transfer (RST, 23 packages):** 0.831 package-level / 0.696 function-level F1 (SymGen-34B 0.255 / 0.276, BLens 0.353 / 0.289)
- **Punstrip (public cross-project split, BLens's own evaluator):** 0.512 full / 0.424 strict, vs. published BLens 0.461 / 0.293 and SymGen-34B trained on Punstrip 0.435 / 0.395.
- **Selective naming:** 0.98 F1 on the 5% of functions ranked most confident, 0.92 at 10%, 0.74 at 20% (ECE 0.03).
- **Cost:** 155x fewer parameters than the 34B baseline; 6.5 GPU-hours of fine-tuning on one A100-40GB (about 200 for the 34B baseline); naming a complete binary takes about a minute end to end, dominated by Ghidra decompilation.

---

## Checkpoints

The trained models are hosted separately because of their size (anonymous view-only link): **https://osf.io/xdvz7/overview?view_only=756b449fad8e4ed4a82847c02342c7fa**

| File | Contents |
|---|---|
| `hydra_lineagebench.zip` (1.2 GB) | CodeT5+ 220M fine-tuned on the LineageBench training tier with caller/callee context; retrieval index (190,133 training embeddings) and its row-to-name table |
| `hydra_punstrip.zip` (1.5 GB) | The second model, trained only on Punstrip's training split, and its 378,060-row index |
| `README.md` | Loading instructions (generation head, retrieval head) |
| `SHA256SUMS_zips.txt` | Checksums; each zip also contains per-file SHA256SUMS |

Re-embedding test functions with these models reproduces the stored test embeddings (cosine 1.000), and greedy decoding reproduces the released generation-head predictions. The router and quality estimator are refit from the released validation records by `scripts/ctx_checks/final_system_tables.py` in seconds, so they ship as code.

---

## Architecture

```
Stripped binary
    |
    v
Input construction (Ghidra headless)
  • decompile function f, replace every FUN_xxxx placeholder with [MASK]
  • caller/callee context: up to 40 identifier tokens (strings + library calls) mined from the
    ±10 address-adjacent functions, ranked by how many neighbours contain them, prepended as a C comment
    x_f = Digest(neighbours) || Mask(Decompile(f))
    |
    v
One backbone: CodeT5+ 220M encoder-decoder, fine-tuned once on (x_f -> name)
  • Generation head (HyDRA-G):  decoder, greedy decoding
                                -> n_gen, confidence c_gen = length-normalised log-probability
  • Retrieval head  (HyDRA-R):  e_f = mean-pooled encoder states
                                cosine k-NN over 190K embedded training functions (FAISS)
                                -> n_ret, top-1 similarity s1, runner-up s2
    |
    v
Router rho(z), z = < s1, s1 - s2, c_gen, s1 - c_gen >
  • MLP (64, 32 hidden units), fit on the validation tier only,
    weighted binary cross-entropy with weight |F1_R - F1_G| per function
  • n_hat = n_ret if rho(z) >= 0.5 else n_gen   (12.5% of test functions go to retrieval)
    |
    v
Abstention alpha(z, rho): regressor -> expected F1 q_hat of the routed name
  • the analyst applies n_hat only if q_hat >= tau; otherwise the function stays FUN_xxxx
```

---

## Key Findings

| Finding | Evidence |
|---|---|
| Lookup and composition are different mechanisms | Retrieval is exact on seen names (83.2% EM) and structurally silent on novel ones (0.1%); the 34B generative model reaches 6.9% EM on the same seen names. Unified designs (retrieval-augmented decoding, retrieve-and-edit, logit fusion, re-ranking) all lost to routing. |
| One fine-tuned model serves both heads | The generation model's own encoder out-retrieves a separately trained contrastive graph encoder (0.140 vs. 0.127 F1; seen-category EM 0.832 vs. 0.708). |
| The name's evidence is often outside the function | 66% of novel-name functions carry none of their name's sub-tokens in their own body; the strings and named library calls of the direct callers and callees supply naming evidence the target lacks, and caller/callee context adds 0.029 F1 to the generation head (0.185 → 0.214; package-level 0.368 → 0.403). |
| Routing needs weighting, not a particular learner | A validation-tuned similarity threshold reaches 0.457 package-level F1 and a per-binary switch 0.467; the learned router reaches 0.470 (+0.012 over the threshold, 95% CI [0.007, 0.020]) and the highest function-level F1. An unweighted router collapses to 96% retrieval; weighted by \|F1_R - F1_G\|, MLP, gradient-boosted trees and logistic regression land within 0.003. |
| Pretrained code prior is most of the payload | CodeT5+ from random initialisation with the same data, caller/callee context and schedule reaches 0.070 function-level / 0.155 package-level F1 (most frequent output 2.0% of predictions); the public checkpoint reaches 0.214 / 0.403. |
| Published evaluations measure recognition | A 32M graph-encoder system scores 0.738 F1 on held-out packages of a binary-level split; the same architecture trained and scored under LineageBench reaches 0.086 function-level / 0.308 package-level F1 (the corpora also differ, so the drop shows the magnitude of the shift rather than one cause). |
| Baselines' F1 is precision bought with abstention | On Punstrip under BLens's evaluator: BLens P 0.656 / R 0.355 (abstains on 46%), HyDRA P 0.514 / R 0.511 (names every function). |

---

## Repository Structure

```
stripped-binary-name-recovery/
├── scripts/
│   ├── design_split_v2.py           # LineageBench: package families, tiers, transfer settings -> data/split_v2.json
│   ├── export_baseline_protocol.py  # Protocol tier records (binary, address, name, transfer setting, category, flags)
│   ├── build_corpus_manifest.py     # Corpus manifest (binaries, packages, compilers, optimisation levels)
│   ├── ctx_checks/a4_build_ctxvar.py # HyDRA inputs: masked Ghidra text + caller/callee context (--mode callgraph; canonical targets)
│   ├── ctx_checks/final_system_tables.py # Every LineageBench number of the final system from the prediction dumps
│   ├── ctx_checks/embed_shard.py, merge_knn.py # Retrieval index: sharded encoder embeddings + top-2 cosine k-NN
│   ├── ctx_checks/neardup_audit.py, e5_runtime.py, p2_rescore.py # Near-duplicate audit, end-to-end cost, 32M-system rescoring
│   ├── fse_revision/                # Router baselines, name-visible exclusion, per-package selective naming, optimisation levels
│   ├── bsim/                        # Ghidra BSim baseline (signature dump, exact similarity, scoring)
│   ├── a4_build_modctx_dm.py        # Address-window context variant (supplementary context-source study)
│   ├── a4_build_modctx.py           # Digest variants used in the ablations
│   ├── a4_build_poolctx.py          #   (wider three-tier digest)
│   ├── a4_build_baptext.py          #   (linearised BAP-IR instead of decompiled text)
│   ├── a4_train_codet5p.py          # Fine-tune CodeT5+ 220M (generation head)
│   ├── a4_predict.py                # Greedy decoding + confidence c_gen for the protocol tiers
│   ├── c_lmemb_knn.py               # Retrieval head: encoder embeddings, cosine k-NN, s1 and margin
│   ├── router3_eval.py              # Router (GBT / MLP), abstention regressor, per-package tables
│   ├── ablation_router.py           # Router feature ablations, selective prediction F1@c%
│   ├── score_pr.py                  # Precision / recall / F1 / EM for every system on identical keys
│   ├── punstrip/                    # Punstrip rebuild, SymGen/BLens glue, BLens-evaluator re-implementation, strata
│   ├── dh2_sbatch/                  # Slurm launchers (cluster paths are placeholders)
│   └── 0[1-4]_*.sh                  # Legacy corpus compilation and BAP lifting pipeline
│
├── src/                             # Legacy BAP-IR pipeline (builds the benchmark; decompiler-free ablation)
│   ├── preprocessing/parse_bap.py   # BAP-IR -> instruction-type token sequence (= body hash for dedup)
│   ├── models/                      # Graph-attention encoder + GRU decoder (earlier system, ablation only)
│   └── evaluation/metrics.py        # split_name, compute_subtoken_f1, compute_subtoken_precision_recall
│
├── baselines/
│   ├── symgen/                      # CodeLlama-34B + LoRA with the authors' pipeline; predictions and logs
│   ├── training_logs/
│
├── results/
│   ├── dualhead_v2/final_cg/        # FINAL SYSTEM (caller/callee): final_tables_cg.json, punstrip_*.json, scratch_cg_scores.json,
│   │                                #   predictions/ (LineageBench + Punstrip prediction dumps of both heads, the routed system and the random-init ablation)
│   ├── dualhead_v2/audit_20260928/  # Independent re-scoring audit of every paper number
│   ├── dualhead_v2/                 # Earlier address-window system: per_pkg_single_backbone.json, score_symgen_full*.json, FINAL_TABLES.md
│   ├── punstrip/                    # Punstrip: score_report_extra_final.json (both scorers), punstrip_strata_v2.json
│   └── experiment_log.md            # Every number in the paper with the job that produced it
│
├── configs/                         # dualhead_v2_*.yaml (current), optimized*.yaml / ablation_model*.yaml (legacy)
├── docs/                            # DATASET_V2_CARD.md, DUALHEAD_HYDRA_PLAN.md, protocol design notes, contributor guides
├── data/split_v2.json               # LineageBench split manifest
├── data/                            # Corpus, decompilations, embeddings: not tracked (see Dataset)
└── checkpoints/                     # Model weights: not tracked (see Dataset)
```

---

## Quick Start

```bash
git clone https://anonymous.4open.science/r/stripped-binary-name-recovery-67EB
cd stripped-binary-name-recovery

# Environment: Python 3.10+, PyTorch 2.5, transformers, faiss, scikit-learn; Ghidra 11.2.1 headless for decompilation; BAP 2.5.0
bash scripts/01_setup_environment.sh
source activate.sh
pip install -r requirements.txt
```

The scripts refer to the workspace that holds the corpus, Ghidra decompilations and embeddings through
`$WORKSPACE` (cluster paths in the Slurm launchers); set it to your copy.

### Full pipeline (headline model)

```bash
# 1. LineageBench: families, tiers, deduplication, linker-visible filter, transfer settings and name categories
python3 scripts/design_split_v2.py
python3 scripts/export_baseline_protocol.py

# 2. Inputs: masked Ghidra decompilation + caller/callee context for train / val / test
python3 scripts/ctx_checks/a4_build_ctxvar.py --mode callgraph

# 3. Generation head: fine-tune CodeT5+ 220M (3 epochs, lr 5e-5, batch 32, bf16, ~6.5 h on one A100-40GB)
python3 scripts/a4_train_codet5p.py --model Salesforce/codet5p-220m --data-dir $WORKSPACE/data/modctx_dm --tag modctx_dm --bf16
python3 scripts/a4_predict.py $WORKSPACE/checkpoints/a4_modctx_dm/best --tiers val,test --tag modctx_dm --bf16

# 4. Retrieval head: embed train / val / test with the fine-tuned encoder; cosine k-NN; s1 and margin
python3 scripts/c_lmemb_knn.py

# 5. Router + abstention (fit on the validation tier only) and the per-package / transfer setting / category tables
python3 scripts/router3_eval.py --a4 $WORKSPACE/results/a4_modctx_dm/val_test_preds.tsv --out results/dualhead_v2/router.json
python3 scripts/score_pr.py $WORKSPACE/blens/LORD-inference-logs-test.txt     # P / R / F1 / EM, all systems, identical keys
python3 scripts/ctx_checks/final_system_tables.py   # every LineageBench number of the final system from the prediction dumps
```

### Baselines

```bash
# SymGen-34B: authors' pipeline, one LoRA epoch on the LineageBench training tier (4 x A100-40GB)
see baselines/symgen/ and scripts/a4_build_symgen_ft.py

# BLens: authors' code, CLAP + PalmTree embeddings extracted by us, 80 + 80 epochs, selection on our validation tier
see scripts/blens_v2/ and results/dualhead_v2/PAPER_NOTES.md

# Ghidra BSim: signatures for every training and test function (Ghidra 11.2.1, medium_nosize), exact top-1 search, same scorer
see scripts/bsim/ (DumpBsimVectors.java, bsim_worker.sh, bsim_query.py, bsim_analyze.py)

# Punstrip: rebuild the 10,047 Debian binaries, train a second HyDRA on Punstrip-train only, score with BLens's evaluator
see results/punstrip/PLAN.md and scripts/punstrip/
```

### HPC (Slurm)

```bash
sbatch scripts/dh2_sbatch/a4_train.sbatch        # fine-tune the generation head
sbatch scripts/dh2_sbatch/a4_predict.sbatch      # decode the protocol tiers
sbatch scripts/punstrip/score_extra_final.sbatch # Punstrip: both scorers, every system
```

---

## Evaluation

Predictions and references are demangled, split on underscores, camel-case and digits, lower-cased and compared
as sub-token multisets: per function TP = |Y_hat ∩ Y|, P = TP / |Y_hat|, R = TP / |Y|, F1 = 2PR / (P + R); exact match (EM)
is case-sensitive canonical string equality. Function-level scores are means over functions; package-level scores are
means of the per-package means (two packages hold 44% of the test functions, so package-level F1 is the headline).

### Main results (LineageBench test tier, 268K functions, 50 packages; every system trained on the same tier)

| System | Params | P (fn) | R (fn) | F1 (fn) | F1 (pkg) | EM | FT F1 (fn / pkg) | RST F1 (fn / pkg) |
|---|---|---|---|---|---|---|---|---|
| SymGen-34B (CodeLlama + LoRA, authors' pipeline) | 34B | 0.153 | 0.144 | 0.144 | 0.194 | 2.9% | 0.118 / 0.142 | 0.276 / 0.255 |
| BLens (authors' code, CLAP + PalmTree) | ~200M | 0.077 | 0.054 | 0.060 | 0.175 | 1.4% | 0.014 / 0.024 | 0.289 / 0.353 |
| GAT encoder + GRU decoder over BAP-IR (32M system above), same training data | 32M | – | – | 0.086 | 0.308 | 5.2% | – / 0.051 | – / 0.609 |
| Ghidra BSim over the same training binaries (Ghidra 11.2.1, exact search) | – | – | – | 0.124 | 0.389 | 9.7% | 0.027 / 0.052 | 0.608 / 0.785 |
| HyDRA-G (generation head only) | 220M | 0.226 | 0.212 | 0.214 | 0.403 | 6.1% | 0.145 / 0.163 | 0.558 / 0.684 |
| HyDRA-R (retrieval head only) | 220M | 0.143 | 0.140 | 0.140 | 0.418 | 10.4% | 0.039 / 0.071 | 0.646 / 0.826 |
| **HyDRA (routed)** | 220M | **0.248** | **0.236** | **0.237** | **0.470** | 11.0% | **0.145** / **0.162** | **0.696** / **0.831** |
| HyDRA with oracle head choice (upper bound) | 220M | – | – | 0.255 | 0.501 | – | 0.160 / 0.184 | 0.728 / 0.873 |

### Context-source study (supplementary; head-level comparison, 2026-09-25)

Controlled comparison of what feeds the generation head's 40-token context digest (same backbone, recipe and budget;
only the set of source functions changes), LineageBench test F1 (fn / pkg): none 0.185 / 0.368; 20 random functions
of the same binary 0.193 / 0.389; ±10 address neighbours 0.213 / 0.400; callers + callees (adopted) 0.214 / 0.403;
address ∪ callers/callees 0.217 / 0.405. Address vs callers/callees is a tie (package-level −0.003, 95% CI [−0.011, +0.005]);
the two heads agree on 12% of names, an oracle choice reaches 0.261, and picking the more confident head gives 0.222.
64% of the ±10 window lies in the target's source file (8% random; 59% on Debian builds). Full tables, locality, layout
deltas and raw outputs: `results/dualhead_v2/context_study/`; builders in `scripts/ctx_checks/`.

### By name category (F1 / EM)

| System | Seen (33.7K, 12.6%) | Novel-known (82.0K, 30.6%) | Novel-OOV (152.4K, 56.8%) |
|---|---|---|---|
| SymGen-34B | 0.262 / 6.9% | 0.168 / 2.3% | 0.106 / 2.3% |
| BLens | 0.382 / 10.3% | 0.019 / 0.0% | 0.011 / 0.1% |
| HyDRA-R | **0.875 / 83.2%** | 0.046 / 0.0% | 0.028 / 0.0% |
| HyDRA-G | 0.677 / 40.6% | **0.197** / 1.9% | **0.121** / 0.8% |
| **HyDRA (routed)** | 0.869 / 79.8% | 0.196 / 1.8% | **0.120** / 0.8% |

Seen: the name occurs in training. Novel-known: unseen name whose sub-tokens all occur in training names.
Novel-OOV: at least one sub-token never seen. Retrieval owns the first category, generation the other two; the
router keeps both.

### Ablations (test tier F1, fn / pkg)

| Variant | F1 (fn / pkg) |
|---|---|
| CodeT5+ 220M from random initialisation (same data, caller/callee context, schedule) | 0.070 / 0.155 (most frequent output 2.0%) |
| Public checkpoint, masked decompiled text only | 0.185 / 0.368 |
| + caller/callee context = HyDRA-G | 0.214 / 0.403 |
| Linearised BAP-IR instead of decompiled text (decompiler-free) | 0.156 / 0.302 (head) |
| Retrieval over a separately trained contrastive graph encoder instead of HyDRA-G's encoder | 0.127 / 0.385 (HyDRA-R: 0.140 / 0.418) |
| Router: unweighted MLP | 0.165 (routes 96% to retrieval) |
| Router: weighted MLP / GBT / logistic regression | 0.237 / 0.470, 0.237 / 0.468, 0.235 / 0.467 |
| Similarity threshold on s1 (validation-tuned) | 0.233 / 0.457 |
| Per-binary switch (whole binary to one head) | 0.228 / 0.467 |

### Zero-shot ARM64 transfer (RQ6, Table 11)

42 C packages absent from LineageBench (all far transfer), built for x86-64 and ARM64 with the same compiler (zig cc / clang 21.1, glibc 2.31) at O0 and O2, scored with the unchanged x86-64-trained system (checkpoint, x86-64 retrieval index, router). Cohort A: 10 packages (`scripts/archx/build.sh`); Cohort B: 32 packages selected under rules written before any build or inference (`scripts/archx/cohortB/ELIGIBILITY_RULES.md`, sources in `source_urls.txt`, recipes in `build_one.sh`, build outcomes in `build_results.txt`; far-transfer check `results/archxB/settings_preinference.json`).

| Set | Packages | Matched functions | HyDRA x86-64 / ARM64 (package F1) | Δ (ARM64 − x86-64), 95% CI |
|---|---|---|---|---|
| Cohort A | 10 | 7,376 | 0.134 / 0.135 | +0.001 [−0.004, +0.007] |
| Cohort B | 32 | 14,596 | 0.142 / 0.141 | −0.001 [−0.005, +0.003] |
| All 42 | 42 | 21,972 | 0.140 / 0.139 | −0.001 [−0.004, +0.002] |

Generation Δ −0.000 [−0.003, +0.003]; retrieval Δ −0.003 [−0.005, −0.001]; 39/42 packages within ±0.02 (per-package plot `results/archxB/arm64_package_scatter.pdf`). Pipeline: `scripts/archx/prep.py` (ground truth, stripping), Ghidra export, `archx_infer.py`, `arm64_cohorts_analyze.py`; predictions in `results/archx/` and `results/archxB/`.

### Selective prediction (abstention score, routed system)

| Coverage | 5% | 10% | 20% | 30% | 50% | 100% |
|---|---|---|---|---|---|---|
| F1 on covered functions | 0.979 | 0.921 | 0.737 | 0.560 | 0.383 | 0.237 |

Expected calibration error 0.032 (mean over five router/regressor seeds); correlation between predicted and actual F1 0.76.
Within packages, the top 10% of functions by predicted F1 score higher than the package as a whole in all 50 test packages
(median package F1 0.153 -> 0.436 on far transfer, 0.917 -> 1.000 on related-software transfer); by setting the top 10% reach
0.53 F1 on far transfer (ECE 0.02) and 0.99 on related-software transfer (ECE 0.14, conservative).

### Robustness checks (scripts in `scripts/fse_revision/`, `scripts/bsim/`, `scripts/ctx_checks/`)

| Check | Result |
|---|---|
| Names visible in the input (3.1% of test functions contain their own canonical name in the model input) | Excluding them: HyDRA 0.450 package-level F1 vs. SymGen-34B 0.170 and BLens 0.172; generation still leads on novel names (0.133 vs. 0.115 function-level); exact recovery of novel names is at most 1.2% for every system |
| Near-duplicate audit (MinHash over BAP instruction-type 5-grams, Jaccard >= 0.8 to any training function) | 1.5% of FT and 16.5% of RST test functions; excluding them HyDRA reaches 0.458, margin over SymGen-34B +0.26 [0.18, 0.35] |
| Per-setting bootstrap over packages | RST +0.58 [0.49, 0.66] and FT +0.020 [0.001, 0.041] over SymGen-34B |
| Compilers (nine packages with GCC and Clang builds) | 0.449 GCC vs. 0.454 Clang package-level F1 |
| Optimisation levels (39 packages built at O0-O3) | 0.484 / 0.487 / 0.483 / 0.483 package-level F1 |
| SymGen-34B training adequacy (949-function validation sample) | package-level 0.178 / 0.177 / 0.178 at steps 1,000 / 1,200 / 1,400; 0.171 for the final adapter |

### Punstrip (public cross-project split, 22,926 functions, identical keys for every system)

| System | P | R | F1 (full) | F1 (strict) | our F1 fn / pkg | seen | novel |
|---|---|---|---|---|---|---|---|
| **HyDRA (routed, trained on Punstrip-train only)** | 0.514 | **0.511** | **0.512** | **0.424** | **0.436 / 0.649** | 0.776 | **0.258** |
| HyDRA-G | 0.481 | 0.485 | 0.483 | 0.407 | 0.398 / 0.626 | 0.659 | 0.263 |
| HyDRA-R | 0.362 | 0.354 | 0.358 | 0.202 | 0.306 / 0.535 | 0.740 | 0.080 |
| SymGen-34B, LoRA on Punstrip-train | 0.439 | 0.430 | 0.435 | 0.395 | 0.316 / 0.434 | 0.416 | 0.264 |
| BLens, published model | **0.656** | 0.355 | 0.461 | 0.293 | 0.394 / 0.622 | **0.775** | 0.196 |
| XFL, published | 0.610 | 0.195 | 0.296 | 0.085 | 0.223 / 0.516 | 0.517 | 0.071 |
| SymLM, published | 0.542 | 0.175 | 0.265 | 0.133 | 0.112 / 0.083 | 0.234 | 0.049 |
| AsmDepictor, published | 0.243 | 0.167 | 0.198 | 0.076 | 0.153 / 0.348 | 0.374 | 0.039 |

P, R, F1 (full) and F1 (strict) under BLens's evaluator (label-set metric over its 1,024 canonical labels; strict removes
duplicate bodies, forbidden labels and crt stubs, 16,405 functions). Re-scoring the authors' csv reproduces their paper
to ±0.001 (BLens 0.461 / 0.293, XFL 0.296 / 0.085).

### Case study (whole binaries, routed system as configured above)

| Binary | Transfer setting | Functions | F1 / EM | F1@10% / EM@10% | F1@50% / EM@50% |
|---|---|---|---|---|---|
| cvs (O0) | far transfer | 1,216 | 0.385 / 27.0% | 0.975 / 91.8% | 0.664 / 52.0% |
| lighttpd (O2) | far transfer | 385 | 0.176 / 0.3% | 0.333 / 0.0% | 0.210 / 0.5% |
| nginx 1.18 (O2) | related-software transfer | 397 | 0.964 / 90.2% | 1.000 / 100.0% | 1.000 / 100.0% |

Debian's shipped `tcpreplay` 4.2.6-1 (Punstrip test, 1,398 functions): the two CVE sites present as functions
(`dlt_en10mb_encode`, CVE-2018-17974; `get_l2len`, CVE-2018-20553) are named exactly with generation confidence >= 0.998 in every
executable that contains them; suite-wide F1 0.764 / EM 60.2%.

### Cost

| System | Params | Training |
|---|---|---|
| **HyDRA** | 220M | 6.5 GPU-h, one A100-40GB |
| BLens (retrained) | ~200M | 53 h + one day of embedding extraction |
| SymGen-34B + LoRA | 34B | ~200 GPU-h |

End to end on one A100 (Ghidra 11.2.1 decompilation with two CPU threads, context construction, generation, embedding,
retrieval): cvs O0 (1,216 functions) 111 s, lighttpd O2 (385) 45 s, nginx 1.18 O2 (397) 60 s. Decompilation dominates
(83 / 36 / 46 s); model stages take 22-35 ms per function; the retrieval index holds 190,133 embeddings in 279 MiB (fp16);
peak GPU memory 11.9 GiB at batch size 32 (`scripts/ctx_checks/e5_runtime.py`).

---

## Dataset

- **Corpus:** 120 open-source packages (versions and forks counted separately), GCC and Clang, O0–O3; 1,890 binaries, 874,803 labelled functions
  (138 duplicate builds and 37 binaries with fewer than 20 functions excluded). Functions rooted from `.eh_frame`
  (median coverage on optimised binaries 99%).
- **Per-function record:** BAP instruction-type token sequence (body hash), Ghidra decompilation with the placeholder
  masked, string literals and named library calls, debug name, linker-visible flag.
- **LineageBench tiers:** 16 package families (>= 35% overlap of names present in < 3 packages); train 59 packages /
  997 binaries, validation 10 / 104 (package-disjoint from both other tiers; coreutils3, csplit2 and cppi are
  reuse-heavy relative to training by design so the router sees both transfer settings), test 50 / 611. Train deduplicated to one pair per (body hash, name):
  434,651 -> 190,151. Validation and test drop bodies that occur in training (-81,988) and linker-visible names (-12,746):
  test 268,178 functions (27 FT packages, 223K functions; 23 RST, 45K), validation 10,617.
- **Punstrip:** the public Debian corpus of XFL / BLens; 10,047 binaries rebuilt from snapshot.debian.org by exact
  symbol-table match; 395K train / 18K val / 23.9K test functions; a second HyDRA trained only on its training split.
- **Not tracked here (size):** decompilations and intermediate embeddings. Checkpoints and retrieval indices: see **Checkpoints** above (https://osf.io/xdvz7/overview?view_only=756b449fad8e4ed4a82847c02342c7fa).

---

## Scoring a new system on LineageBench

Join your predictions on `(binary, address)` with the protocol tier records, canonicalise (demangle, split, lower-case)
and score with `src/evaluation/metrics.py` (`compute_subtoken_f1`, `compute_subtoken_precision_recall`); report
function-level and package-level means, per transfer setting (FT / RST) and per name category. Prediction dumps of every system
in the paper are under `results/`, so a new comparison needs no retraining of the baselines.

---

## References

- He, J., Ivanov, P., Tsankov, P., Raychev, V., & Vechev, M. (2018). **Debin: Predicting Debug Information in Stripped Binaries.** CCS'18.
- David, Y., Alon, U., & Yahav, E. (2020). **Neural Reverse Engineering of Stripped Binaries using Augmented Control Flow Graphs** (NERO). OOPSLA'20.
- Jin, X., Pei, K., Won, J. Y., & Lin, Z. (2022). **SymLM: Predicting Function Names in Stripped Binaries via Context-Sensitive Execution-Aware Code Embeddings.** CCS'22.
- Patrick-Evans, J., Dannehl, M., & Kinder, J. (2023). **XFL: Naming Functions in Binaries with Extreme Multi-Label Learning.** IEEE S&P'23.
- Benoit, T., Wang, Y., Dannehl, M., & Kinder, J. (2025). **BLens: Contrastive Captioning of Binary Functions using Ensemble Embedding.** USENIX Security'25.
- Jiang, L., Jin, X., & Lin, Z. (2025). **Beyond Classification: Inferring Function Names in Stripped Binaries via Domain Adapted LLMs** (SymGen). NDSS'25.
- Ye, G., et al. (2024). **Epitome: Improving Function Name Recovery in Stripped Binaries** (project-split evaluation). FSE'24.
- Wang, Y., Le, H., Gotmare, A., Bui, N., Li, J., & Hoi, S. (2023). **CodeT5+: Open Code Large Language Models for Code Understanding and Generation.** EMNLP'23.
- Allamanis, M. (2019). **The Adverse Effects of Code Duplication in Machine Learning Models of Code.** Onward!'19.
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2020). **Generalization through Memorization: Nearest Neighbor Language Models.** ICLR'20.

---

## License

MIT License (see `LICENSE`).
