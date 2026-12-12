# Report: MSA sparse-attention forward over NVFP4 K/V port

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/msa_sparse_atten_fwd_nvfp4_kv/`
from `python -m mvtools.example {check --unpinned, faults, cost, gpu} msa_sparse_atten_fwd_nvfp4_kv`; the rows are
in [report.csv](report.csv).

## Differences from the original

The generated CUDA differs from the original's only by plan.md's changes (the two `.cu` files of a gather4 row,
variable numbers normalized):

- `tcgen05.fence::after_thread_sync` after the softmax's `bar_s_full` wait, the MMA warp's `bar_p_full` /
  `bar_o_empty` waits (steady loop and drain) and its `bar_p_last_full` wait inside each PV, and the epilogue's
  `bar_o_full` wait;
- `tcgen05.fence::before_thread_sync` before the softmax's `bar_p_full` and `bar_p_last_full` arrives and the
  epilogue's `bar_o_empty` arrive;
- `tcgen05.wait::ld` in the softmax before the `bar_p_full` fence (after the first three P stores' `wait::st`);
- warp 15's `setmaxnreg.dec 48` inside `if (cta_valid_work)`;
- gather4 (`qhead_per_kv` 1, 2, 4): warp 8 lane 0's `bar_q_full` arrive after the gathers and the loop body's
  closing `bar.sync 9`, instead of before the gathers;
- the prologue's second `__syncthreads()` is `bar.sync 0, 512` (the take of the `published` link: the same barrier);
- an unused `uchar*` declaration (the checker's byte view of the Q ring).

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences** (as in the BF16/FP8 sibling). S (the QK commit to the softmax),
   P (the softmax's stores to the MMA warp's PV, in two pieces) and O (the PV commit to the epilogue, the epilogue's
   loads back to the next PV) change hands between warps through mbarriers, with no
   `tcgen05.fence::after_thread_sync` after the wait and no `tcgen05.fence::before_thread_sync` before the arrive.
   PTX ISA 9.3 §9.7.17.6.4.2-4: after the wait, "tcgen05.fence::after_thread_sync is needed". MK reports each site
   on the original's code (controls below).
2. **S handed back without `tcgen05.wait::ld`.** Unlike the sibling, this kernel consumes the S registers of its
   `tcgen05.ld` without ever waiting for the loads before `bar_s_empty` hands the columns back to the MMA warp, whose
   QK(`qi + 2`) rewrites them. §9.7.17.6.4.4: "the producer threads that issue the asynchronous tcgen05
   instructions must explicitly wait for the instructions' completion before synchronizing with the consumer
   threads" (`tcgen05.ld; tcgen05.wait::ld; tcgen05.fence::before_thread_sync; mbarrier.arrive`); §9.7.17.6.4.5: a
   register dependency "does not imply any other form of ordering ... To enforce such memory orderings and avoiding
   anti-dependency hazards around tcgen05.ld, tcgen05.wait::ld must be used." MK reports it on the original's code
   (an S load unordered with the later QK write: control `no_s_load_wait`). The repair waits after every S register
   has been consumed, so it does not stall.
3. **`setmaxnreg` in part of a warpgroup** (as in the sibling). In a CTA past the work count, warps 12-14 skip their
   `setmaxnreg.dec`, and warp 15, which is not gated, executes its own. §9.7.20.5: "If a setmaxnreg instruction is
   not executed by all warps in the warpgroup, then the behavior is undefined." Every schedule has such CTAs.
   Upstream Racecheck reports it on the original (`setmaxnreg_divergence`), as does MK.

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, on a loaded machine). Upstream Racecheck and
Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| tma_qh16_bf16_f32 | clean 5.3 s | Racecheck error, Synccheck incomplete | Racecheck error, Synccheck error |
| gather4_qh2_bf16_bf16 | clean 1.7 s | as above | as above |
| gather4_qh1_kv2 | clean 1.7 s | as above | as above |
| fp8_qh16_fp8_temp | clean 3.8 s | as above | as above |
| fp8_gather4_qh4_temp | clean 1.5 s | as above | as above |
| fp8_kgs0_qh8 | clean 2.6 s | as above | as above |
| bf16_kgs0_qh4 | clean 2.7 s | as above | as above |
| paged_seqused_varlen_qh8 | clean 5.7 s | as above | as above |
| paged_fp8_qh16 | clean 6.2 s | as above | as above |
| empty_item_qh16 | clean 1.9 s | as above | as above |
| noncausal_qh4_f16 | clean 1.3 s | as above | as above |
| large_edge_b1_s1024_bf16q_t4 (55 items) | clean 10.9 s | as above | as above |
| large_paged_edge_b1_s2048_fp8q_t4 (124 items) | clean 27.3 s | as above | as above |
| large_qh1_s8192_bf16q_t16 (329 items, up to 7 groups) | clean 106.6 s | not run | not run |
| large_varlen_b3_s4096_bf16q_qh8_t8 (320 items, up to 32 groups) | clean 249.6 s | not run | not run |

On the original, Racecheck stops at warp 15's `setmaxnreg` (defect 3), where Synccheck reports incomplete. On the
marker-erased program, both run to the kernel's exit and report only `completion_source_not_quiescent`: in a CTA
past the work count, thread 0's prologue arms `bar_k_tma` with `expect_tx` and nothing completes it. PTX does not
require a phase to complete before the kernel exits, and MK accepts it (checker-design §3.8). Racecheck also lists
`tmem_lifetime_review` (a review, not an error) on both: an S `tcgen05.ld` followed by the same thread's P
`tcgen05.st` over the upper S columns. A thread's `tcgen05.ld` -> `tcgen05.st` is a pipelined pair in the PTX table
MK follows (§9.7.17.6.2 of PTX 9.4 and later; the 9.3 list has five pairs, none of them ld/st), so it is not
counted as a defect. The two largest frontiers take hours upstream; they were not run there. The largest frontier's
249.6 s was measured unpinned on a machine at load 140-210 (the sibling's same row: 174 s).

## Soundness controls

76 cells, 66 the expected `error`, 10 the expected `clean`:

| Injected change | Frontiers | Verdict |
|---|---|---|
| each repair undone: the fence after `bar_s_full`, before `bar_p_full`, before `bar_p_last_full`, after the PV's waits (steady loop, drain), after `bar_p_last_full`, after `bar_o_full`, before `bar_o_empty`; the S-load `wait::ld`; warp 15's `setmaxnreg` ungated | tma_qh16, gather4_qh2 | error |
| the gather4 `bar_q_full` arrive back before the gathers | gather4_qh2, gather4_qh1 | error |
| each link's take removed: `q_empty`, `q_full`, `s_full`, `s_empty` | tma_qh16, gather4_qh2 | error |
| the row metadata read without the `published` take (the barrier kept); the split words not handed over with `s_full`, or not returned with `s_empty` | tma_qh16 | error |
| global memory declared short: a token's output rows, the K box, a token's Q rows | tma_qh16 | error |
| the original's synchronization removed: the dequantization's `bar_k_tma`/`bar_v_tma` wait and its `fence.proxy.async` (rolled and pair loops) | tma_qh16, fp8_qh16 | error |
| ... the K load warp's staging arrive, the dequantization's ready arrive; the MMA warp's `bar_p_full`, `bar_o_empty` waits (loop, drain), late-P wait, its O-full, P-empty and P-last-empty commits, its `bar.sync 8` before the dealloc; the softmax's `bar_p_last_empty`, `bar_p_empty`, `bar_stats_empty` waits, both `wait::st`, both P arrives; the epilogue's `bar_o_full` wait, its decode `bar.sync`, its O-load `wait::ld`, its O-empty and stats-empty arrives; the TMA path's metadata `bar.sync 9` | tma_qh16 | error |
| ... the rolled epilogue's O-load `wait::ld` | fp8_qh16 | error |
| ... the gather4 path's two `bar.sync 9` (after the metadata stores, after the gathers) | gather4_qh2 | error |
| ... the MMA warp's `bar_k` and `bar_v` waits | tma_qh16, fp8_qh16 | clean |
| ... the dequantization's `bar.sync 11`; the load warps' `bar.sync 10`; the `fence.proxy.async` after the row statistics; the epilogue's entry `bar.sync` and its closing one, each alone; the TMA path's first `bar.sync 9` | tma_qh16 | clean |

The ten clean cells are synchronization of the original that another of its own already covers. Every thread of
both softmax warpgroups joins `bar.sync 8` with the MMA warp after its own dequantization stores and proxy fence,
before the first QK (the original's comment says so), which covers `bar.sync 11` and the `bar_k`/`bar_v` waits;
removing the proxy fence instead is an error. The two load warps share no memory. `s_scale` is read only by the
generic proxy. A warpgroup's groups all use its own epilogue cache slot, so the entry and closing `bar.sync` each
order the previous group's cache reads before the next decode, and either alone is covered by the other; removing
the decode `bar.sync` is an error. On the TMA path only warp 8 writes the load metadata, and the metadata `bar.sync`
of the group between orders the other warps' reads of a slot before its rewrite. The original's prologue
(`fence.mbarrier_init`, the barrier inits, the first `bar.sync 0`) is Residual and has no control.

## Checker cost

`COST_CASES`, count-only (unpinned, on a loaded machine):

| Series | Size | MK (count-only) | dispatch |
|---|---:|---:|---:|
| sequence length (the edge row: `qhead_per_kv` 2, top-k 4) | 1024 / 2048 / 4096 | 12.9 / 27.0 / 53.4 s | 247548 / 541764 / 1114742 |

The only counted term, dispatch, grows with alpha 1.13 and 1.04; MK time with exponents 1.07 and 0.99.

## GPU

KCoral (B200): every GPU case matches the original byte for byte. The 15 frontiers run their checker inputs (the
same work records, lengths and data, the record of no queries included; outputs filled with 0xA5) and the 14
benchmark rows run `original.prepare_data`: correct 29/29 (evidence `gpu-2026-11-19T201903`). Performance, the 14
`BENCH_CONFIGS` rows: geometric mean 1.002, maximum 1.014 (`ring48k_bf16q_qh16_t16`; 1.001 in the previous run,
`gpu-2026-11-19T193316`), none over 1.03.

| Row | Original (µs) | Port (µs) | Ratio | Noise |
|---|---:|---:|---:|---:|
| ring48k_bf16q_qh16_t16 | 1030.6 | 1045.5 | 1.014 | 0.995 |
| ulysses384k_bf16q_qh2_t4 | 520.9 | 521.3 | 1.001 | 1.000 |
| long96k_bf16q_qh2_t16 | 335.3 | 336.3 | 1.003 | 1.000 |
| varlen_b3_s8192_bf16q_qh4_t16 | 250.1 | 249.5 | 0.998 | 1.000 |
| varlen_b3_s4096_bf16q_qh8_t8 | 127.6 | 127.6 | 1.000 | 1.000 |
| qh1_s8192_bf16q_t16 | 41.5 | 41.7 | 1.005 | 1.000 |
| ring48k_fp8q_qh16_t16 | 1383.5 | 1384.3 | 1.001 | 1.000 |
| fp8q_gather4_s16384_qh4_t16 | 188.7 | 190.6 | 1.010 | 0.999 |
| fp8q_partial_fp8_s8192_qh8_t8 | 125.8 | 126.2 | 1.003 | 0.999 |
| edge_b1_s1024_bf16q_t4 | 9.4 | 9.5 | 1.007 | 1.001 |
| paged_ring48k_bf16q_qh16_t16 | 1032.1 | 1027.3 | 0.995 | 0.998 |
| paged_ring48k_fp8q_qh16_t16 | 1384.6 | 1385.1 | 1.000 | 1.000 |
| paged_seqused_bf16q_s16384_qh4_t16 | 363.4 | 362.5 | 0.997 | 1.001 |
| paged_edge_b1_s2048_fp8q_t4 | 8.8 | 8.8 | 0.999 | 0.997 |
