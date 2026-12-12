# Report: MSA sparse-attention forward port

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/msa_sparse_atten_fwd/` from
`python -m mvtools.example {check --unpinned, faults, cost, gpu} msa_sparse_atten_fwd`; the rows are in
[report.csv](report.csv).

## Differences from the original

The generated CUDA differs from the original's only by plan.md's changes (the two `.cu` files of a gather4 row,
variable numbers normalized):

- `tcgen05.fence::after_thread_sync` after the softmax's `bar_s_full` wait, the MMA warp's `bar_p_full` /
  `bar_o_empty` waits (steady loop and drain) and its `bar_p_last_full` wait inside each PV, and the epilogue's
  `bar_o_full` wait;
- `tcgen05.fence::before_thread_sync` before the softmax's `bar_p_full` and `bar_p_last_full` arrives and the
  epilogue's `bar_o_empty` arrive;
- warp 15's `setmaxnreg.dec 48` inside `if (cta_valid_work)`;
- gather4 (`qhead_per_kv` 1, 2, 4): warp 8 lane 0's `bar_q_full` arrive after the gathers and the loop body's
  closing `bar.sync 9`, instead of before the gathers;
- the prologue's `__syncthreads()` is `bar.sync 0, 512` (the take of the `published` link: the same barrier);
- an unused `uchar*` declaration (the checker's byte view of the Q ring).

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences.** S (the QK commit to the softmax), P (the softmax's stores to
   the MMA warp's PV, in two pieces) and O (the PV commit to the epilogue, the epilogue's loads back to the next PV)
   change hands between warps through mbarriers, with no `tcgen05.fence::after_thread_sync` after the wait and no
   `tcgen05.fence::before_thread_sync` before the arrive. PTX ISA 9.3 §9.7.17.6.4.2-4: after the wait,
   "tcgen05.fence::after_thread_sync is needed". MK reports each site on the original's code (controls below).
2. **`setmaxnreg` in part of a warpgroup.** The grid is the schedule's capacity, larger than its work count. In a CTA
   past the work count, warps 12-14 skip their `setmaxnreg.dec`, and warp 15, which is not gated, executes its own.
   §9.7.20.5: "If a setmaxnreg instruction is not executed by all warps in the warpgroup, then the behavior is
   undefined." Every schedule has such CTAs. Upstream Racecheck reports it on the original
   (`setmaxnreg_divergence`), as does MK. The original's comment places the ungated `setmaxnreg` as MSA's CuTe
   source does (`atten_fwd.py` :991-992; that source is not installed here).

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, with other jobs). Upstream Racecheck and
Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| tma_qh16_bf16_f32 | clean 5.5 s | Racecheck error, Synccheck incomplete | Racecheck error, Synccheck error |
| gather4_qh2_bf16_bf16 | clean 1.4 s | as above | as above |
| gather4_qh1_kv2 | clean 1.3 s | as above | as above |
| fp8_qh16_fp8_temp | clean 3.7 s | as above | as above |
| fp8_gather4_qh4_temp | clean 1.5 s | as above | as above |
| fp8kv_gather4_qh4 | clean 2.0 s | as above | as above |
| fp8_pvbf16_qh8 | clean 2.7 s | as above | as above |
| paged_seqused_varlen_qh8 | clean 5.6 s | as above | as above |
| paged_fp8kv_qh16 | clean 5.5 s | as above | as above |
| empty_item_fp8kv_qh16 | clean 2.0 s | as above | as above |
| noncausal_qh4_f16 | clean 1.2 s | as above | as above |
| large_edge_b1_s1024_bf16_t4 (55 items) | clean 13.3 s | as above | as above |
| large_paged_edge_b1_s2048_bf16_t4 (124 items) | clean 25.8 s | as above | as above |
| large_qh1_s8192_bf16_t16 (329 items, up to 7 groups) | clean 100.1 s | not run | not run |
| large_varlen_b3_s4096_qh8_t8 (320 items, up to 32 groups) | clean 173.6 s | not run | not run |

On the original, Racecheck stops at warp 15's `setmaxnreg` (defect 2), where Synccheck reports incomplete. On the
marker-erased program, both run to the kernel's exit and report only `completion_source_not_quiescent`: in a CTA
past the work count, thread 0's prologue arms `bar_k` (or `bar_k_tma`) with `expect_tx` and nothing completes it.
PTX does not require a phase to complete before the kernel exits, and MK accepts it (checker-design §3.8). The two
largest frontiers take hours upstream; they were not run there.

## Soundness controls

34 cells, each the expected `error`:

| Injected change | Frontiers |
|---|---|
| each repair undone: the fence after `bar_s_full`, before `bar_p_full`, before `bar_p_last_full`, after the PV's waits (steady loop, drain), after `bar_p_last_full`, after `bar_o_full`, before `bar_o_empty`; warp 15's `setmaxnreg` ungated | tma_qh16, gather4_qh2 |
| the gather4 `bar_q_full` arrive back before the gathers | gather4_qh2, gather4_qh1 |
| each link's take removed: `q_empty`, `q_full`, `s_full`, `s_empty` | tma_qh16, gather4_qh2 |
| the row metadata read without the `published` take (the barrier kept); the split words not handed over with `s_full`, or not returned with `s_empty` | tma_qh16 |
| global memory declared short: a token's output rows, the K box, a token's Q rows | tma_qh16 |

Two fences the first version added were not required, and the port does not keep them: after the softmax's
`bar_p_empty` waits and after the MMA warp's `bar_s_empty` wait (plan.md, difference 1).

## Checker cost

`COST_CASES`, count-only (unpinned, with other jobs):

| Series | Size | MK (count-only) | dispatch |
|---|---:|---:|---:|
| sequence length (the edge row: `qhead_per_kv` 2, top-k 4) | 1024 / 2048 / 4096 | 11.4 / 22.4 / 45.1 s | 211408 / 461306 / 950366 |

The only counted term, dispatch, grows with alpha 1.13 and 1.04; MK time with exponents 0.98 and 1.01.

## GPU

KCoral (B200): every GPU case matches the original byte for byte. The 15 frontiers run their checker inputs (the
same work records, lengths and data, the record of no queries included; outputs filled with 0xA5): 15/15 (evidence
`gpu-2026-11-19T183419`). The 14 benchmark rows run `original.prepare_data` (correct 14/14, evidence
`gpu-2026-11-19T180716`). Performance, the 14 `BENCH_CONFIGS` rows: geometric mean 0.999, maximum 1.005
(`ring48k_bf16_qh16_t16`), none over 1.03.

| Row | Original (µs) | Port (µs) | Ratio | Noise |
|---|---:|---:|---:|---:|
| ring48k_bf16_qh16_t16 | 1444.7 | 1451.2 | 1.005 | 1.007 |
| ulysses384k_bf16_qh2_t4 | 582.7 | 583.0 | 1.000 | 1.000 |
| long96k_bf16_qh2_t16 | 413.4 | 412.3 | 0.997 | 1.000 |
| varlen_b3_s8192_qh4_t16 | 263.3 | 262.8 | 0.998 | 1.001 |
| varlen_b3_s4096_qh8_t8 | 134.7 | 135.0 | 1.002 | 0.999 |
| qh1_s8192_bf16_t16 | 43.5 | 43.6 | 1.001 | 1.000 |
| ring48k_fp8_qh16_t16 | 1347.2 | 1340.6 | 0.995 | 1.000 |
| fp8kv_s16384_qh4_t16 | 246.2 | 246.7 | 1.002 | 1.000 |
| fp8_pvbf16_s8192_qh8_t8 | 115.9 | 116.2 | 1.002 | 0.999 |
| edge_b1_s1024_bf16_t4 | 7.8 | 7.8 | 1.000 | 1.000 |
| paged_ring48k_bf16_qh16_t16 | 1391.9 | 1385.0 | 0.995 | 0.982 |
| paged_seqused_bf16_s16384_qh4_t16 | 464.2 | 464.4 | 1.000 | 1.000 |
| paged_fp8_s16384_qh16_t16 | 910.6 | 908.5 | 0.998 | 1.000 |
| paged_edge_b1_s2048_bf16_t4 | 8.1 | 8.1 | 0.997 | 0.998 |
