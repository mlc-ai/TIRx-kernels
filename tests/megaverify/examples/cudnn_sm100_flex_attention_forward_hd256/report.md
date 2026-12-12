# Report: cuDNN SM100 FlexAttention forward (head dim 256) port

Checks of [plan.md](plan.md) on 2026-11-20 (tvm-tirx 0.1.0, TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c); evidence in `.scratch/example-results/cudnn_sm100_flex_attention_forward_hd256/` from `python -m mvtools.example {check --unpinned, faults, cost, gpu}`; rows in report.csv.

## Differences from the original

The generated CUDA differs by plan.md's changes:
- the tcgen05 fences of difference 2;
- the arming arrives after the copies and the try_cancel (difference 1);
- with two CTAs, the `.relaxed.cluster` arrives and waits, and `fence.release.sync_restrict::shared::cta.cluster` before each clc_empty arrive (difference 3).

## Defects of the original

1. **TMEM handoffs without tcgen05 fences.** PTX 9.3 §9.7.17.6.4.2: "tcgen05.fence::after_thread_sync is needed". MK reports each site with the original's code (the no_*_fence controls). Upstream does not model these fences.
2. **Cross-CTA arrivals at CTA scope (two CTAs).** Affected: score_empty, p_full, o_empty, clc_empty and tmem_dealloc_bar.
   - §8.7: operations are morally strong only if each "specifies a *scope* that includes the thread executing the other operation".
   - §9.7.17.7.1: with .cta_group::2, "issuing warp and peer CTA warp must synchronize Tensor Memory accesses before attempting to collectively deallocate".
   - MK reports each one with the original's spelling (cta_scope_* controls). Upstream does not distinguish scopes.

## Checkers

| Frontier | MK | Upstream original | Upstream erased |
|---|---|---|---|
| cta1_fixed_mha_causal | clean 1.5 s | review, clean | review, clean |
| cta1_fixed_gqa4_causal_fp16 | clean 1.5 s | review, clean | review, clean |
| cta2_fixed_mha_causal | clean 4.6 s | review, clean | incomplete, incomplete |
| cta2_fixed_gqa4_causal_fp16 | clean 4.1 s | review, clean | incomplete, incomplete |
| cta1_varlen_gqa4_longformer | clean 4.8 s | not run | not run |
| cta2_varlen_mha_hstu_fp16_nolse | clean 3.4 s | not run | not run |
| cta2_varlen_mha_tree_bfs | clean 4.5 s | not run | not run |
| cta1_fixed_mha_tree_dfs_per_head | clean 2.4 s | review, clean | review, clean |
| cta1_fixed_gqa4_sink_local_fp16 | clean 7.6 s | review, clean | review, clean |
| cta2_fixed_mha_document_causal | clean 10.7 s | review, clean | incomplete, incomplete |
| cta2_fixed_gqa4_empty_fp16_nolse | clean 2.4 s | clean, clean | incomplete, incomplete |
| cta1_fixed_mha_empty_nolse | clean 1.3 s | clean, clean | clean, clean |
| large_local_bf16_cta1_fixed_mha_s3584_sm4 | clean 25.2 s | not run | not run |
| large_sink_local_fp16_cta2_varlen_gqa4_s4096_sm4 | clean 41.1 s | not run | not run |
| large_document_causal_bf16_cta1_fixed_h1_s16384_sm5 | clean 144.9 s | not run | not run |

Notes on upstream:
- Racecheck's review is the correction warp's tcgen05.ld followed by tcgen05.st on the same columns, a pipelined pair of the same warp in PTX 9.5 (§9.7.18.6.2: `tcgen05.ld.sync.aligned -> tcgen05.st.sync.aligned`).
- The erased two-CTA program is incomplete because NumSim has no model of the sync_restrict helper.
- Varlen frontiers do not run: NumSim rejects the zero batch stride of their TensorMaps.

## Soundness controls

71 cells (47 controls), each the expected error:
- each repair undone;
- each original wait, wait::ld / wait::st, proxy fence, named barrier and bulk wait removed;
- each link take without its memory;
- launcher pieces one row short.

Five fences added at first were dropped because their controls stayed clean: other synchronization of the protocol already orders those accesses.

## Checker cost (count-only, MK seconds)

- items per CTA 8 / 16 / 32: 4.6 / 9.4 / 20.7 s
- blocks per item 8 / 16 / 32: 2.0 / 8.8 / 30.7 s; the work itself grows as the square of the item length
- items per cluster 16 / 32 / 64: 14.1 / 26.8 / 56.8 s

## GPU

<!-- gpu -->
KCoral: every frontier and benchmark configuration byte for byte against the original (143/143); 128 timed: geometric mean 0.998, maximum 1.015 (`p_tree_bfs_bf16_cta2_fixed_mha_lse`), none above 1.03, noise 0.970-1.028.
<!-- /gpu -->
