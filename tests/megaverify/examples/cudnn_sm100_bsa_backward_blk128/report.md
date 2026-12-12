# Report: cuDNN SM100 blk128 block-sparse attention backward migration

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.example check|faults|gpu|cost
cudnn_sm100_bsa_backward_blk128` (`check --unpinned`; `.scratch/example-results/cudnn_sm100_bsa_backward_blk128/`),
summarized in [report.csv](report.csv).

## Verify

`original.py` equals the pinned source (SHA-256). The generated CUDA of the row statistics and the conversions equals
the original's. The backward kernel's differs only by the changes of plan.md: the moved `arrive.expect_tx` of
`q_full` and `do_full`, and the added `tcgen05.fence` instructions (dumped for p01 and p08
with `python -m mvtools.source`).

## Checkers

MK checks `program.py` (unpinned, on a loaded machine, up to 14 jobs at once; times are indicative). Upstream
Racecheck and Synccheck check `original.py` and the program with its markers erased (`mk.lowering.lower`), run
directly through `tirx_harness`.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| d128_sq600_skv255_kv2 | clean 4.1 s | Racecheck error (proxy), Synccheck clean | clean |
| b2_h2_d64_sq257_skv641_maxkv4_empty_bshd | clean 3.5 s | clean | clean |
| d128_sq600_skv255_kv2_bucket3 | clean 3.8 s | Racecheck error (proxy), Synccheck clean | clean |
| b2_d64_sq449_skv300_kv2_bucket3 | clean 2.8 s | Racecheck error (proxy), Synccheck clean | clean |
| prepare_b2_h2_d64_sq129_bshd | clean 0.1 s | clean | clean |
| prepare_d128_sq65 | clean 0.0 s | clean | clean |
| convert_dq_d128_sq65 | clean 0.1 s | clean | clean |
| convert_dk_b2_h2_d64_sq449_skv300_bshd | clean 0.2 s | clean | clean |
| convert_dv_d128_sq449_skv300 | clean 0.2 s | clean | clean |
| large_p00_d64_sq128_skv4096_kv16 | clean 3.8 s | not run | not run |
| large_p01_d128_sq512_skv4096_kv16 | clean 7.7 s | not run | not run |
| large_p03_h8_d64_sq4097_skv8191_maxkv32_var | clean 176.5 s | not run | not run |
| large_p04_b2_h4_d128_sq4097_skv8191_maxkv32_empty | clean 211.4 s | not run | not run |
| large_p08_h1_d128_sq49153_skv8191_maxkv32_var_g2 | clean 368.0 s (219.5 s run alone) | not run | not run |
| large_p12_h4_d128_sq8192_skv4096_kv16_bshd | clean 245.4 s (156.2 s with one other job) | not run | not run |
| large_prepare_p10_d128_sq524288 | clean 57.8 s | not run | not run |
| large_convert_dq_p10_d128_sq524288 | clean 82.2 s | not run | not run |
| large_convert_dk_p08_h4_d128_sq49153_skv8191 | clean 4.2 s | not run | not run |

p08 at one head is the only large frontier with two query groups; with 18 jobs sharing the CPU set it exceeded the
300 s limit (368 s), run alone 219.5 s. The pinned timing is the coordinator's.

On the empty-items frontier upstream does not find the proxy defect on the original: it depends on the schedule.
Upstream reports nothing for the missing TMEM fences; MK reports each site through the controls.

## Defects of the original

1. **TMEM fences.** The backward kernel synchronizes Tensor Memory without the tcgen05 fences PTX 9.3 requires
   (9.7.17.6.4: `tcgen05.fence::after_thread_sync` "is needed" after the synchronization that observes another
   thread's tcgen05 work; the producer's `tcgen05.wait::ld` or `wait::st`, then `tcgen05.fence::before_thread_sync`,
   before its arrive or barrier). This includes the compute warps' hand-offs between their two workgroups through
   `bar.sync 3` (P stored into S columns, dS into dP columns, that the other workgroup loaded). MK reports each site
   on the original's code (controls below).

cuDNN Frontend's blk128 backward (`csrc/bwd/sm100_blk128/bsa_bwd_sm100.py`) has the same code: `fence_view_async_tmem_load`
/ `_store` (the tcgen05 waits) without `tcgen05.fence` around its TMEM hand-offs. The port repairs it (plan.md,
changes 2-3). Unlike
the blk64 backward, the deallocation waits for every TMEM user (`bar.sync 5, 416`): no lifetime defect.

## Port differences

The arming order of `q_full` and `do_full` (plan.md, change 1) and the `dkdv_full` link that hands the alias regions
to the epilogue (plan.md, Decomposition; no instruction).

## Soundness controls

38 controls, each the expected `error`:

| Injected change | Frontier |
|---|---|
| each repair undone: the MMA's fences after `s_empty` (first and later dV), `ds_full` (loop and last dK), `dp_empty`; the compute warps' fences after `s_full`, `dp_full`, `ds_empty`, `dkdv_full` and after the P barrier, and before the S-load barrier, `s_empty`'s barrier, the dP-load barrier, `dp_empty` and `dkdv_empty`; the reduce warps' fences after `dq_full` and before `dq_empty` | d128_sq600_skv255_kv2 |
| each link's take removed: `q_empty`, `q_full`, `do_empty`, `do_full`, `dkdv_full`; K not carried by the first `q_full` | d128_sq600_skv255_kv2 |
| the last Q or dO releases giving the whole buffer (the alias part to the tail); the epilogue's alias 16 bytes short | d128_sq600_skv255_kv2 |
| global memory declared short: every box, the dK/dV store boxes, an edge's dQ rows, the LSE and sum rows, the task's edges and offsets | d128_sq600_skv255_kv2 |
| a stage's dK/dV accumulator columns short | d128_sq600_skv255_kv2_bucket3 |
| a task without edges: its zeroed dK/dV rows one row short | b2_h2_d64_sq257_skv641_maxkv4_empty_bshd |
| row statistics: the dQ accumulator tile short; conversion: the tile's rows one short | prepare_d128_sq65, convert_dv_d128_sq449_skv300 |

With a fence after each dP-load barrier as well, or one before the deallocation, removing it left MK clean, so the
program does not add them.

## Checker cost

`COST_CASES`, count-only (unpinned):

| Series | Size | MK (count-only) | dispatch |
|---|---:|---:|---:|
| queries (edges a task, one head) | 2048 / 4096 / 8192 | 8.8 / 16.2 / 24.0 s | 1006688 / 1945696 / 3823712 |
| heads (CTAs, 4096 queries) | 1 / 2 / 4 | 16.4 / 23.1 / 34.3 s | 1945696 / 3891392 / 7782784 |

The only counted term, dispatch, grows with alpha 0.95-0.97 along queries and 1.00 along heads; MK time grows
sublinearly (exponents 0.49-0.88). The longest benchmark items (p07, p09-p11) are beyond the 300 s limit (plan.md,
Known gaps).

## GPU

KCoral (B200): every GPU case agrees with the original (31: the 18 frontiers and the 13 benchmark rows), byte for
byte except where the original's own result depends on the order of floating-point additions from several CTAs
(the dQ accumulator and output always; dK and dV with more than one query group). There two runs of the original
differ too (local B200: p02 5052225 dQ accumulator words, at most 2.3e-7 of the field's largest magnitude, and 801
dQ outputs; p08 9443958 and 1283; p01 39700 and 7), and the program agrees within that spread (frontier.py
`gpu_same`: 2^-16 of the field's largest magnitude, one bf16 step more for the outputs). Performance, all 13
`benchmark_configs()` rows: geometric mean 1.001, maximum 1.006 (p05), none over 1.03; 0.998-1.006 across the rows.
