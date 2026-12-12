# Report: cuDNN SM100 blk64 block-sparse attention backward migration

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.example check|faults|gpu|cost
cudnn_sm100_bsa_backward_blk64` (`check --unpinned`; `.scratch/example-results/cudnn_sm100_bsa_backward_blk64/`),
summarized in [report.csv](report.csv).

## Verify

`original.py` equals the pinned source (SHA-256). The generated CUDA of the backward kernel differs from the
original's only by the changes of plan.md: the moved `arrive.expect_tx` of `q_full` and `do_full`, the added
`tcgen05.fence` instructions, and the reduce warps' `bar.arrive 4, 384` with the compute
warps' `bar.sync 4, 384`. The row statistics and conversion kernels are the original with Task markers.

## Checkers

MK checks `program.py` (unpinned, on a loaded machine; times are indicative). Upstream Racecheck and Synccheck check
`original.py` and the program with its markers erased (`mk.lowering.lower`), run directly through `tirx_harness`.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| h1_sq640_skv256_kv4 | clean 1.4 s | Racecheck error (proxy), Synccheck error (TMEM lifetime) | clean |
| b2_h2_sq545_skv255_kv4_nomask | clean 2.2 s | Racecheck error, Synccheck error | clean |
| h2_sq257_skv512_maxkv4_empty | clean 2.1 s | clean | clean |
| b2_h1_sq449_skv511_kv4_bucket3 | clean 2.9 s | Racecheck error, Synccheck error | clean |
| prepare_b2_h2_sq65 | clean 0.1 s | clean | clean |
| convert_b2_h2_sq65_skv255 | clean 0.3 s | clean | clean |
| convert_sq17_skv130 | clean 0.1 s | clean | clean |
| large_p01_h2_sq4097_skv8191_kv64 | clean 76.6 s | not run | not run |
| large_p05_b2_h4_sq4097_skv8191_maxkv32_empty | clean 147.1 s | not run | not run |
| large_prepare_p09_h2_sq69633 | clean 12.2 s | not run | not run |
| large_convert_p09_h2_sq69633_skv8191 | clean 24.7 s | not run | not run |

On the empty-items frontier upstream finds neither defect on the original: both depend on the schedule (a P buffer
written again while the dV MMA's read is unordered with it, a deallocation that overtakes the last dQ load). MK
reports the deallocation through its control, which removes the repair from the program.

## Defects of the original

1. **TMEM fences.** The backward kernel synchronizes Tensor Memory without the tcgen05 fences PTX 9.3 requires
   (9.7.17.6.4: `tcgen05.fence::after_thread_sync` "is needed" after the wait that observes another thread's tcgen05
   work; the producer's `tcgen05.wait::ld`, then `tcgen05.fence::before_thread_sync`, before its arrive). MK reports
   each site on the original's code (controls below); upstream does not.
2. **Deallocation before the last dQ.** Warp 8 deallocates the TMEM after a barrier of the compute warps alone; the
   last dQ MMA (issued after the dK commit they waited for) and the reduce warps' load of it may still be running.
   PTX 9.3 9.7.17.5: "Before attempting to deallocate Tensor Memory, it suffices to ensure that there are no
   concurrent Tensor Memory accesses". Upstream Synccheck reports it on the original ("dynamic TMEM access columns
   [128, 129) are not covered by any live allocation").

cuDNN Frontend's own blk64 backward (`bsa_bwd_sm100.py` at the reference commit) has the same code: no tcgen05
fences around its TMEM hand-offs and the deallocation after `epilogue_sync_barrier` of the compute warps. The port
repairs both (plan.md, changes 2-4).

## Soundness controls

27 controls, each the expected `error`:

| Injected change | Frontier |
|---|---|
| each repair undone: the MMA's fences after `s_empty`, `ds_full`/`dp_empty`, `dq_empty`/`do_full` and before the last dK; the compute warps' fences after `s_full`, `ds_empty`, `dkdv_full` and before `s_empty`, `dp_empty`, `dkdv_empty`; the reduce warps' fences after `dq_full` and before `dq_empty`; the deallocation after the compute warps only | h1_sq640_skv256_kv4 |
| each link's take removed: `q_empty`, `q_full`, `do_empty`, `do_full`; K not carried by the first `q_full` | h1_sq640_skv256_kv4 |
| global memory declared short: a Q box, a pair's dQ rows, the dK/dV rows, a query block's LSE and sum rows, the task's edges | h1_sq640_skv256_kv4 |
| row statistics: a tile's sums one row short; conversion: the tile's rows one short | prepare_b2_h2_sq65, convert_b2_h2_sq65_skv255 |

The MMA warp's first QK, dP and dV, and every dV, need no fence: with one there, removing it left MK clean, so the
program does not add them.

## Checker cost

`COST_CASES`, count-only (unpinned):

| Series | Size | MK (count-only) | dispatch |
|---|---:|---:|---:|
| queries (edges a task, one head) | 1024 / 2048 / 4096 | 13.7 / 19.4 / 31.0 s | 1322749 / 2126692 / 3865481 |
| heads (CTAs, 4097 queries) | 1 / 2 / 4 | 31.6 / 58.9 / 118.3 s | 3914174 / 7830005 / 15660010 |

The only counted term, dispatch, grows with alpha 0.69-0.86 along queries and 1.00 along heads; MK time grows at
most linearly (exponents 0.50-1.01). p09's backward (about 8.5 times p01's work) is beyond the 300 s limit (plan.md,
Known gaps).

## GPU

KCoral (B200): every GPU case agrees with the original (23: the 11 frontiers and the 12 benchmark rows), byte for
byte except where the original's own result depends on the order of floating-point additions from several CTAs (dQ
always; dK and dV with more than one query group). There two runs of the original differ too (on p01, 797366 dQ
accumulator words and 132 dQ outputs), and the program agrees within that spread (frontier.py `gpu_same`: 2^-16 of
the field's largest magnitude, one bf16 step more for the outputs). Performance, all 12 `benchmark_configs()` rows:
geometric mean 0.998, maximum 1.001 (p10), none over 1.03; 0.995-1.001 across the rows.
