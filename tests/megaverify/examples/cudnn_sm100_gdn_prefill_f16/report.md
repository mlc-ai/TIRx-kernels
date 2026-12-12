# Report: cuDNN SM100 GDN FP16/BF16 prefill port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_gdn_prefill_f16/`
from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_gdn_prefill_f16`; the rows are
in [report.csv](report.csv). Every case is the ordered launch sequence (prologue, main).

## Differences from the original

The prologue is the original with task markers. The main kernel's generated CUDA differs from the original's by
plan.md's changes:

- `tcgen05.fence::after_thread_sync` after CG0's `CG0_ACC_READY` wait, CG1's `STATE_ACC_READY`, `K_STATE_READY`,
  `O_ACC_READY`, `U_ACC_READY`, `O_FINAL_READY` waits and the MMA warp's `CG0_ACC_DONE`, `STATE_INP_READY`,
  `Y_INP_READY`, `O_SCALE_DONE`, `U_INP_READY`, `DECAY_U_READY` waits; in CG0's A warps before their loads;
- `tcgen05.fence::before_thread_sync` before CG1's `STATE_INP_READY`, `Y_INP_READY`, `O_SCALE_DONE`,
  `U_INP_READY`, `DECAY_U_READY` and `TMEM_DONE` arrives and at the end of each chunk, before CG0's
  `CG0_ACC_DONE` arrive, and after the KK loads and the final-state loads (each with `tcgen05.wait::ld`);
  `tcgen05.wait::ld` before `Y_INP_READY` and `U_INP_READY`;
- `fence.proxy.async.shared::cta` in CG1 before its `Y_INP_READY` arrive (the V stage);
- `__syncwarp()` before the elected `SCHED_DONE` and `CKPT_READY` arrives;
- a `STATE_SCALE_DONE` wait in CG1 after each `STATE_ACC_READY` wait, and in the MMA warp before the empty
  `STATE_ACC_READY` commit of a row with an initial state;
- `cp.async.mbarrier.arrive.noinc.shared::cta` for `.shared`; unused declarations of the checker's shared views.

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences and waits** (plan.md changes 1-3). Every TMEM handoff between
   the MMA warp, CG0 and CG1 lacks `tcgen05.fence::after_thread_sync` after the wait (PTX 9.3 §9.7.17.6.4.2: "As
   tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed") and, for a
   thread release, the producer's `tcgen05.wait::ld` and `tcgen05.fence::before_thread_sync` (§9.7.17.6.4.4: "the
   producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the instructions'
   completion before synchronizing with the consumer threads"). CG0's KK loads are never waited before the other
   pair half releases the stage; CG1's K·S and U loads are not waited before their columns are handed back. MK
   reports each site (controls); upstream Racecheck asks for review of TMEM reuse after `tcgen05.ld`.
2. **Proxy race on the V stage** (change 4). The V stage is rewritten by TMA after CG1's `ldmatrix` reads, with no
   proxy fence (§9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence").
   Upstream Racecheck reports the V-stage race on the original (CG1's read, the TMA warp's write) where no checkpoint
   race comes first.
3. **Releases by an elected lane** (changes 7, 9). The other lanes' scheduler-ticket reads and checkpoint stores are
   not ordered before the elected lane's arrive: `elect.sync` (§9.7.14.15) states no memory ordering;
   `bar.warp.sync` (§9.7.14.2) "also guarantee[s] memory ordering among threads participating in barrier". Upstream
   Racecheck reports the checkpoint race on the original (a CG1 lane's staging store, the epilogue's TMA read) on
   every checkpoint frontier; MK reports the scheduler race on `pairwise_05`.
4. **`STATE_ACC_READY` two phases ahead** (change 8). With an initial state and several rows on a CTA, the MMA warp's
   empty commit of row r+1 can complete before CG1 waits the last GEMM 7 of row r; CG1's parity then names a phase
   two behind (§9.7.14.16.19: try_wait is "valid only for: the current incomplete phase ... the immediately
   preceding phase") and CG1 would wait its own row's GEMM 7: a hang. MK reports it on `pairwise_00`, `pairwise_04`,
   `pairwise_06` and `split_ckpt128_dynamic`.

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, with other jobs). Upstream Racecheck and
Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program (`mk.lowering.lower`), one
launch at a time: the prologue on its inputs, then the main kernel on the prologue's work rows (captured from an MK
run of the prologue) and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes
them. The prologues are clean on both.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| pairwise_02 | clean 0.7 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_04 | clean 2.6 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_01 | clean 0.8 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_00 | clean 4.2 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_03 | clean 3.1 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_05 | clean 3.2 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_06 | clean 1.9 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_08 | clean 1.1 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_07 | clean 2.2 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_11 | clean 1.0 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_10 | clean 2.0 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_09 | clean 4.0 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_12 | clean 1.4 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| pairwise_13 | clean 2.4 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| split_ckpt128_dynamic | clean 2.4 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| split_ckpt64_static | clean 2.2 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| ring_wrap_one_cta | clean 3.2 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| ring_wrap_init_one_cta | clean 3.0 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| sort_64_rows | clean 7.8 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| over_capacity_direct | clean 21.6 s | clean | clean |
| large_b4_s2048_h8_16cta_nostate | clean 27.1 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| large_b4_s2048_h8_16cta_state | clean 26.7 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |
| large_b1_s8192_h4_4cta_nostate | clean 40.4 s | Racecheck error, Synccheck error | Racecheck review, Synccheck clean |

On the original, Racecheck stops at the checkpoint staging race (defect 3) or, without checkpoints, the V-stage
race (defect 2); Synccheck at CG1's second `STATE_SCALE_DONE` arrive (`mbarrier_arrive_before_consumption`, plan.md
change 6: a requirement of the checkers, not of PTX). On the marker-erased program Synccheck is clean and Racecheck
asks for review of TMEM reuse after `tcgen05.ld` (it cannot see the register dependency). `over_capacity_direct`
(one-chunk rows, no checkpoints) is clean on both.

## Soundness controls

107 cells, each the expected `error` (`faults-2026-11-20T033418`): every repair and port difference undone (the
TMEM fences and waits of CG0 and CG1, `fence=False` on four TMEM takes, the V proxy fence, the three
`__syncwarp`s, the two `STATE_SCALE_DONE` waits, the end-of-chunk and `TMEM_DONE` fences, the unclipped output
box); every link's take and every link's give removed (28 links); the inverse's first and last `bar.sync 2`, the
sort's and the key reduction's `__syncthreads`; the source's publication fences (T_inv, A, O and checkpoint
staging), the A and O loads' `wait::ld`, `STATE_INP`'s `wait::st`, the output's `wait_group.read`, the K/Q/V and
output tensormap acquires. Controls MK accepts are not kept (plan.md, known gaps): the seed's `bar.sync 4` and
`tcgen05.wait::st`, the prologue's tensormap release.

## Checker cost

`COST_CASES` (`perf_b4_s{2048,4096,8192}_h64`'s per-CTA work on 16 CTAs), count-only, unpinned: MK 11.1 / 24.6 /
42.4 s, exponents 1.14 and 0.79; no counted term. The large frontiers take 27-40 s.

## GPU

KCoral (B200), `gpu-2026-11-20T034020`: correct 41/41 (the 23 frontiers on their checker configurations and the 18
benchmark rows, byte for byte). Performance, the 18 `BENCH_CONFIGS` rows: geometric mean 1.013, maximum 1.022
(`perf_b1_s8192_h64_state`), none over 1.03.

| Row | Original (µs) | Port (µs) | Ratio | Noise |
|---|---:|---:|---:|---:|
| perf_b4_s2048_h64_nostate | 142.3 | 144.5 | 1.015 | 1.000 |
| perf_b4_s4096_h64_nostate | 261.7 | 266.1 | 1.017 | 1.000 |
| perf_b4_s8192_h64_nostate | 513.8 | 521.2 | 1.014 | 1.005 |
| perf_b4_s16384_h64_nostate | 1045.6 | 1052.3 | 1.006 | 1.006 |
| perf_b4_s32768_h64_nostate | 2157.0 | 2182.4 | 1.012 | 0.997 |
| perf_b1_s8192_h64_nostate | 248.9 | 253.0 | 1.016 | 1.000 |
| perf_b2_s8192_h64_nostate | 254.4 | 258.5 | 1.016 | 1.001 |
| perf_b8_s8192_h64_nostate | 1046.3 | 1050.9 | 1.004 | 1.002 |
| perf_b16_s8192_h64_nostate | 2006.6 | 2018.2 | 1.006 | 0.999 |
| perf_b4_s2048_h64_state | 194.6 | 197.5 | 1.015 | 1.000 |
| perf_b4_s4096_h64_state | 369.7 | 375.4 | 1.015 | 1.000 |
| perf_b4_s8192_h64_state | 723.1 | 733.1 | 1.014 | 1.000 |
| perf_b4_s16384_h64_state | 1438.4 | 1456.6 | 1.013 | 1.004 |
| perf_b4_s32768_h64_state | 2966.2 | 2968.2 | 1.001 | 0.999 |
| perf_b1_s8192_h64_state | 322.3 | 329.6 | 1.022 | 0.999 |
| perf_b2_s8192_h64_state | 358.9 | 366.5 | 1.021 | 1.000 |
| perf_b8_s8192_h64_state | 1458.3 | 1483.5 | 1.017 | 0.998 |
| perf_b16_s8192_h64_state | 2760.6 | 2804.1 | 1.016 | 1.006 |

The placements of the V-stage fence and of CG1's `STATE_SCALE_DONE` wait were chosen on KCoral (three rows, each
variant twice): before `V_DONE` the fence cost 1.5-2% on the rows without state, and CG1's wait before its arrive
1.5-2% on the rows with state; the MMA warp waiting before GEMM 7 cost 4.6% on `perf_b1_s8192_h64_state`. With
every added instruction removed the program times 1.00 (scaffolding only).
