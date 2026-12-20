# Test-tier evaluations made during development

Generated 2026-10-01 from the evaluation outputs of every generation head (`results/a4_<tag>/*eval*.json`, date = file modification time, UTC).
The paper's model-selection rule uses only the validation tier; the list below documents every head whose predictions were also scored on the test tier before the submission freeze (2026-10-01).

Decisions informed by test scores: two. (1) On 2026-08-26 the head trained with an additional GNU-heavy external corpus (`a4_codet5p220m_symgen_v2`) scored higher on validation but lower on test than the head without it (`a4_codet5p220m_v1`); the corpus was not used in later training. (2) On 2026-08-27 three variants of the BAP-graph retrieval encoder of an earlier design (C1) tied on validation and the soft-label λ=1.0 variant was picked on test; that retrieval head was replaced in September by nearest-neighbour retrieval over the CodeT5+ encoder and is not part of the final system. The final system's checkpoint, context source (`ctxcallgraph_dm_v1`, highest validation score among context variants), router and thresholds were selected on the validation tier; package assignments and filtering rules were not chosen by test score.
Rows dated 2026-09-30 (`ccs_*`) are post-hoc analyses (target library-call study) that are not used for any model choice; `*_scratch_*` is the reported random-initialisation ablation.

| date | head (results/a4_<tag>) | test fn F1 | test pkg F1 | val pkg F1 |
|---|---|---:|---:|---:|
| 2026-08-26 | `a4_codet5p220m_symgen_v2` | 0.1776 | 0.3477 | 0.3963 |
| 2026-08-26 | `a4_codet5p220m_v1` | 0.1852 | 0.368 | 0.3606 |
| 2026-08-28 | `a4_codet5p220m_v1_seed43` | 0.1851 | 0.3695 | 0.3522 |
| 2026-08-31 | `a4_codet5p220m_baptext_v1` | 0.1561 | 0.3022 | 0.2969 |
| 2026-09-02 | `a4_codet5p220m_modctx_dm_v1` | 0.2125 | 0.4 | 0.3594 |
| 2026-09-02 | `a4_codet5p220m_modctx_p2v1` | 0.201 | 0.3763 | 0.3323 |
| 2026-09-02 | `a4_codet5p220m_modctx_v1` | 0.2095 | 0.393 | 0.3563 |
| 2026-09-02 | `a4_codet5p220m_poolctx_dm_v1` | 0.2157 | 0.3931 | 0.3401 |
| 2026-09-02 | `a4_codet5p220m_poolctx_v1` | 0.2169 | 0.398 | 0.3606 |
| 2026-09-03 | `a4_codet5p220m_scratch_v1` | 0.0691 | 0.1588 | 0.1314 |
| 2026-09-04 | `a4_punstrip_zeroshot_v2dm` | 0.2366 | 0.2488 | 0.2682 |
| 2026-09-15 | `a4_punstrip_modctx_v1` | 0.4013 | 0.6012 | 0.6079 |
| 2026-09-25 | `a4_codet5p220m_ctxaddrcall_dm_v1` | 0.2165 | 0.4052 | 0.356 |
| 2026-09-25 | `a4_codet5p220m_ctxcallgraph_dm_v1` | 0.2138 | 0.403 | 0.368 |
| 2026-09-25 | `a4_codet5p220m_ctxrandom_dm_v1` | 0.1927 | 0.3891 | 0.3569 |
| 2026-09-25 | `a4_modctx_dm_sens_addrcall` | 0.2157 | 0.4019 | - |
| 2026-09-25 | `a4_modctx_dm_sens_callgraph` | 0.196 | 0.3585 | - |
| 2026-09-25 | `a4_modctx_dm_sens_empty` | 0.1703 | 0.3095 | - |
| 2026-09-25 | `a4_modctx_dm_sens_random` | 0.1836 | 0.3521 | - |
| 2026-09-25 | `a4_modctx_dm_sens_random_excl_s1` | 0.1825 | 0.3417 | - |
| 2026-09-25 | `a4_modctx_dm_sens_random_excl_s2` | 0.1827 | 0.3444 | - |
| 2026-09-25 | `a4_modctx_dm_sens_su` | 0.1619 | 0.2897 | - |
| 2026-09-25 | `a4_modctx_dm_sens_win10` | 0.2125 | 0.4 | - |
| 2026-09-25 | `a4_modctx_dm_sens_win20` | 0.2114 | 0.3957 | - |
| 2026-09-25 | `a4_modctx_dm_sens_win5` | 0.2078 | 0.3939 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_addrcall_s1` | 0.4042 | 0.6018 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_callgraph` | 0.3428 | 0.5643 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_empty` | 0.3265 | 0.5509 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_random` | 0.3683 | 0.5889 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_random_excl_s1` | 0.3629 | 0.5785 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_random_excl_s2` | 0.3609 | 0.576 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_win10` | 0.4013 | 0.6012 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_win20` | 0.3999 | 0.6017 | - |
| 2026-09-25 | `a4_punstrip_modctx_sens_win5` | 0.3966 | 0.5983 | - |
| 2026-09-26 | `a4_codet5p220m_ctxaddrm_dm_v1` | 0.1659 | 0.2688 | 0.3423 |
| 2026-09-26 | `a4_codet5p220m_ctxb1_role_dm_v1` | 0.2126 | 0.4038 | 0.3674 |
| 2026-09-26 | `a4_codet5p220m_ctxb2_bal_dm_v1` | 0.2186 | 0.4027 | 0.3768 |
| 2026-09-26 | `a4_codet5p220m_ctxb3_sig_dm_v1` | 0.2138 | 0.4027 | 0.377 |
| 2026-09-26 | `a4_codet5p220m_ctxb4_typed_dm_v1` | 0.2105 | 0.3986 | 0.3675 |
| 2026-09-26 | `a4_codet5p220m_ctxdff_dm_v1` | 0.1481 | 0.254 | 0.3205 |
| 2026-09-26 | `a4_codet5p220m_ctxnonem_dm_v1` | 0.146 | 0.2444 | 0.3331 |
| 2026-09-26 | `a4_codet5p220m_ctxsfo_dm_v1` | 0.1614 | 0.2512 | 0.3344 |
| 2026-09-26 | `a4_modctx_dm_sens_du` | 0.1542 | 0.28 | - |
| 2026-09-26 | `a4_punstrip_ctxaddrcall_v1` | 0.4087 | 0.6036 | 0.6115 |
| 2026-09-26 | `a4_punstrip_ctxcallgraph_v1` | 0.3862 | 0.6206 | 0.6138 |
| 2026-09-26 | `a4_punstrip_ctxnone_v1` | 0.3726 | 0.5844 | 0.5809 |
| 2026-09-26 | `a4_punstrip_ctxrandom_excl_v1` | 0.3934 | 0.5925 | 0.5905 |
| 2026-09-28 | `a4_punstrip_cg_p_test_0` | 0.3491 | 0.6228 | - |
| 2026-09-28 | `a4_punstrip_cg_p_test_1` | 0.423 | 0.6182 | - |
| 2026-09-29 | `a4_codet5p220m_ctxcallgraph_dm_scratch_std_v1_pred` | 0.0696 | 0.1547 | - |
| 2026-09-30 | `a4_ccs_T0_call_s42_eval` | 0.1933 | 0.3754 | - |
| 2026-09-30 | `a4_ccs_T0_cg_s123_eval` | 0.2085 | 0.3927 | - |
| 2026-09-30 | `a4_ccs_T0_cg_s42_eval` | 0.2088 | 0.3915 | - |
| 2026-09-30 | `a4_ccs_T0_cg_s7_eval` | 0.2109 | 0.3933 | - |
| 2026-09-30 | `a4_ccs_T0_none_s123_eval` | 0.1879 | 0.3667 | - |
| 2026-09-30 | `a4_ccs_T0_none_s42_eval` | 0.1891 | 0.3672 | - |
| 2026-09-30 | `a4_ccs_T0_none_s7_eval` | 0.1896 | 0.3704 | - |
| 2026-09-30 | `a4_ccs_T0_str_s42_eval` | 0.2088 | 0.3937 | - |
| 2026-09-30 | `a4_ccs_T1_call_s42_eval` | 0.1985 | 0.3884 | - |
| 2026-09-30 | `a4_ccs_T1_cg_s123_eval` | 0.2139 | 0.4008 | - |
| 2026-09-30 | `a4_ccs_T1_cg_s42_eval` | 0.2117 | 0.4015 | - |
| 2026-09-30 | `a4_ccs_T1_cg_s7_eval` | 0.2131 | 0.4011 | - |
| 2026-09-30 | `a4_ccs_T1_none_s123_eval` | 0.1937 | 0.3766 | - |
| 2026-09-30 | `a4_ccs_T1_none_s42_eval` | 0.1916 | 0.368 | - |
| 2026-09-30 | `a4_ccs_T1_none_s7_eval` | 0.1905 | 0.3777 | - |
| 2026-09-30 | `a4_ccs_T1_str_s42_eval` | 0.2141 | 0.4008 | - |

Retrieval-encoder, router and quality-estimator variants (Table 8, RQ3, RQ4) are fitted on validation only; their test scores, including the variants that were not adopted, are in `results/dualhead_v2/final_cg/*.json` (router_baselines_E1.json, final_tables_cg.json).
Punstrip heads (`a4_punstrip_*`) were scored on Punstrip's test split; Punstrip's validation split was used for model and router selection.
