# Report: DeepSeek-V4 sparse MLA (multishape) port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0, TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/mla_dsv4_multishape/` from `python -m mvtools.example {check --unpinned, faults, cost, gpu} mla_dsv4_multishape`; the rows are in [report.csv](report.csv). Both device programs the entry dispatches to are ported: the split-K program (one launch, or the main launch and its split tail as an ordered sequence) and the H128 BF16 prefill dual-issuer kernel.

## Differences from the original

The contracts spell some instructions differently: `try_wait` loops on the barrier's address, `cp.async.mbarrier.arrive.noinc.shared::cta`, and `^ 0` on some parities. The physical byte views are declared but unused, and erased markers leave empty `if` blocks. Apart from these, the generated CUDA differs from the original's only by plan.md's changes:

- split-K:
  - `bar.warp.sync` before the statistics arm (layout G two-pass, C > 1).
  - The FP8 layout E two-pass chunks 2-3 wait `pv_half[1]` instead of `pv_half[0]`.
  - `tcgen05.fence::before_thread_sync` at the end of the epilogue and after the softmax's tail wait.
- H128:
  - `p_empty` and `t_out_empty` arrive and wait `.relaxed.cluster`.
  - `so_full` arrives relaxed at cluster scope after `fence.release.sync_restrict::shared::cta.cluster` and is waited `.acquire.cluster`.
  - The deallocation moves after the final `cluster_sync`.
  - `tcgen05.fence::before_thread_sync` after the QK's job loop.
  - `q_consumed` is committed to CTA 0 only.
  - All four gather lanes wait each Q unit's `k_empty`.
  - The Q copier's `k_ready` waits spin without the suspend hint.

## Defects of the original

1. **Split-K layout G two-pass statistics race** (decode H = 8/16/32 with a compressed pool, 24 rows). Warp 4's lanes store the CTA's `stats_all[rank]` and warps 5-7 read them. The reads are ordered only through `stats_full`, which warp 4's lane 0 arms, and nothing orders lanes 1-31's stores before lane 0's arrive (PTX 8.7.1, data race). Upstream Racecheck reports it on the original (write by warp 4 lane 1, read by warp 5 lane 1). Repair: `bar.warp.sync` before the arm. Control `sk_no_stats_warp_sync`.
2. **Split-K FP8 layout E two-pass staging race** (decode FP8 H = 64/128 two-pass, 6 rows). Warps 6-7 stage chunks 2-3 over V bytes `[16 KB, 32 KB)` of the 32 KB FP8 stage after waiting `pv_half[0]`. That commit precedes the second PV half, which reads those bytes (PTX 9.7.18.12.1: a commit tracks the thread's prior tcgen05 operations). Upstream Racecheck reports "no async->generic proxy bridge" between the PV's read and warp 6's store. Repair: those chunks wait `pv_half[1]`. Control `sk_pv_half_original`.
3. **Split-K deallocation fence.** The epilogue's last `tcgen05.ld` are not fenced before the synchronization that precedes the deallocation (PTX 9.7.18.6; head64/head128 change 3). Repair: `tcgen05.fence::before_thread_sync` at the end of the epilogue. Controls `sk_no_dealloc_fence(_c1)`.
4. **H128 cross-CTA arrivals at CTA scope** on CTA 0's `p_empty`, `so_full` and `t_out_empty` (PTX 9.7.15.16.16 defaults; 8.7, morally strong; 8.7.1). Repair as small_topk change 1. Controls `h_cta_scope_*`.
5. **H128 `cta_group::2` deallocation** without synchronizing with the peer CTA (PTX 9.7.18.7.1). Repair as small_topk change 4: after the final `cluster_sync`. Control `h_dealloc_in_role`.

## Checkers

MK on `program.py` (`check --unpinned`, `check-2026-11-20T080102`): every frontier is clean.

| Frontier | MK (s) | Racecheck (original) | Synccheck (original) | Racecheck / Synccheck (erased) |
|---|---|---|---|---|
| d_h64_swa_bf16, d_h64_swa_fp8, d_h8_swa_bf16, d_h8_swa_fp8 | 0.4, 0.2, 0.3, 0.2 | clean | clean | clean / clean |
| d_h64_c5b2_bf16, d_h64_c5b2_fp8, d_h64_c5b2_bf16_len70 | 2.5, 1.5, 0.8 | clean | clean | clean / clean |
| d_h64_c5b1_bf16, d_h64_c7b1_bf16, d_h64_c5b1_bf16_swa32 | 1.7, 2.1, 1.9 | clean | clean | clean / clean |
| d_h64_c5b1_fp8, d_h64_c7b1_fp8 | 1.3, 1.5 | error (defect 2) | clean | clean / clean |
| d_h8_c3b1_bf16, d_h8_c3b1_fp8_len100, d_h8_c5b1_fp8, d_h16_c4b1_fp8, d_h32_c6b1_bf16, d_h32_c5b1_fp8_swa32 | 0.7, 0.4, 0.9, 0.7, 2.0, 1.0 | error (defect 1) | clean | clean / clean |
| h128_q65_short, h128_q65_long_rising | 6.7, 13.3 | review | clean | incomplete / incomplete |
| large_d_h128_c5b4_bf16, _fp8, _rising, large_d_h128_c4b2_bf16, _fp8 | 17.8, 13.7, 4.9, 11.7, 8.1 | | | |
| large_p_h64_bf16_items4, _rising_items4, large_p_h64_fp8_items4, large_p_h128_fp8_tail_items2 | 2.9, 3.2, 1.8, 6.4 | | | |
| large_h128_s386_short, large_h128_s386 | 20.0, 59.7 | | | |

The slowest frontier is the H128 release row as it runs (152 CTAs, about five jobs each), 59.7 s unpinned.

On the original, upstream Racecheck asks for review of H128 reads through the ring's pool aliases. On the erased H128 program, both upstream checkers stop at the contract's `fence.release.sync_restrict` helper, which NumSim does not execute; small_topk's `so_full` stops at the same helper. Neither upstream checker models the tcgen05 fences, the cluster-scope rule or M-pos.

## Soundness controls

55 cells, each the expected `error` (`faults-2026-11-20T080412`):

- Every repair and port difference undone.
- Each link's give or take without its memory:
  - split-K: `q_ready`; `k_ready` (also one byte short); `mask_ready`; the `k_empty` take and give; `s_ready` without the stage; `s_free`; `q_tmem_ready` at block 2; `peer_ready`; `recv_full`; `stats_full`; the announce's Q.
  - H128: `umma_ready`, `so_full`, `softmax_ready`, `k_empty`, the gather's `k_ready`, `valid_full`, `tq_ready`, `q_consumed`, `p_empty`.
- The source's waits, barriers and fences removed where a frontier executes them:
  - split-K: `s_free`; `p_ready`; `p_free` before P, before a rescale and at the tail; `bar.sync 3`; `bar.sync 11`; the pair barrier; the proxy fences after `k_empty` and before a send; the fence before `s_free`.
  - H128: `m_ready`, `li_empty`, `li_full`, `q_released`, the rescale's `softmax_ready`, a pair barrier, `bar.sync 1`, `t_out_empty`, the fences before `p_empty` and before the S stores.

Two removals that MK accepts are not kept (plan.md, Controls).

## Checker cost

`COST_CASES`, count-only (`cost-2026-11-20T080511`):

| Series | Sizes | MK (s) |
|---|---|---|
| decode tokens | 1, 2, 4 | 1.0, 1.5, 1.5 |
| FP8 prefill items | 2, 4, 8 | 0.8, 0.8, 1.0 |
| H128 tokens | 65, 97, 129 | 3.9, 6.3, 8.0 |

The dispatch count grows linearly in every series (alpha 0.98-1.01). MK's time exponents are 0.05-1.23 (unpinned, parallel workers).

## GPU

KCoral (B200), `gpu-2026-11-20T090706`: correct 125/125, byte for byte (the 31 frontiers on their checker configurations and the 94 release rows).

Performance of the 94 `CONFIGS` rows: geometric mean 0.999, maximum 1.018 (`decode_h64_swa512_topk4x_c1024_k512_fp8_hnd`, 8.4 → 8.5 µs), none over 1.03, noise 0.997-1.004.

| Row | Original (µs) | Port (µs) | Ratio |
|---|---:|---:|---:|
| decode_h64_swa512_topk4x_c1024_k512_fp8_hnd | 8.4 | 8.5 | 1.018 |
| decode_h64_swa512_topk4x_c1024_k512_fp8_nhd | 8.4 | 8.5 | 1.017 |
| decode_h64_swa1024_topk4x_c2048_k512_fp8_nhd | 8.4 | 8.6 | 1.016 |
| prefill_h128_swa4096_topk4x_c4096_k1024_bf16_hnd (H128 kernel) | 143.6 | 145.8 | 1.015 |
| prefill_h128_swa16384_topk4x_c16384_k1024_bf16_hnd (H128 kernel) | 145.0 | 146.7 | 1.012 |
| prefill_h64_swa4096_topk4x_c4096_k512_bf16_hnd (Q in TMEM) | 49.1 | | 0.998 |
| prefill_h128_swa4096_topk4x_c4096_k1024_fp8_hnd (main + tail) | 107.5 | | 0.999 |

The split tail's launches are timed in order on one stream on both sides; the source runs them on two streams.

## Open

- The split tail's two launches run concurrently on two streams in the source; MK checks them as an ordered sequence (they share no written memory). `check_sequence` models ordered launches only.
- The PTX section numbers follow the 9.5 table of contents; the quoted sentences are those of the accepted ports' citations.
