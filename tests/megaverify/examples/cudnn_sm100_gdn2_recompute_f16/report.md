# Report: cuDNN SM100 GDN2 FP16/BF16 state recompute port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0, TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_gdn2_recompute_f16/` from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_gdn2_recompute_f16`; the rows are in [report.csv](report.csv). Every case is the ordered launch sequence (prologue, main). The port follows the GDN2 engine of `cudnn_sm100_gdn2_prefill_f16` (decomposition, K_DECAY share rejoin, chunks without a state, change 5) and the two-launch structure and checkpoint tasks of [cudnn_sm100_gdn_recompute_f16](../cudnn_sm100_gdn_recompute_f16/report.md).

## Differences from the original

The prologue is the original with task markers and a view of each grid-constant base TensorMap's 128 bytes (an unused declaration). The main kernel's generated CUDA differs from the original's by plan.md's changes:

- `tcgen05.fence::after_thread_sync` after CG1's `K_STATE_READY`, `U_ACC_READY`, `RESTORE_DONE` waits and the TCGEN warp's `STATE_INP_READY`, `STATE_READ`, `Y_INP_READY`, `U_INP_READY` waits;
- `tcgen05.wait::ld` and `tcgen05.fence::before_thread_sync` before CG1's `STATE_INP_READY` (seed and recurrent chunks), `Y_INP_READY` and `U_INP_READY` arrives and after the final-state loads; `tcgen05.fence::before_thread_sync` before `STATE_READ` and `TMEM_DONE`;
- `fence.proxy.async.shared::cta` in CG1 before the `V_DONE`/`W_DONE` arrives, which follow the `Y_INP_READY` arrive (the source arrives them before it);
- `__syncwarp()` before each consumer's elected `SCHED_DONE` arrive;
- in state chunks, the TCGEN warp's wait of its own `DIAG_DONE` phase before the `U_INP_READY` wait;
- the zero fill's `__syncthreads()` as `bar.sync 0, 512`; CG0's four marker-only registers of recent row starts (dead code); unused declarations of the checker's shared and parameter views.

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences and load waits** (plan.md change 1). No `tcgen05.fence::after_thread_sync` after the waits that observe a commit or another thread's `tcgen05.ld/st` (PTX 9.5 §9.7.18.6.4.2), and CG1 hands TMEM on with neither `tcgen05.wait::ld` for its loads nor `tcgen05.fence::before_thread_sync` (§9.7.18.6.4.4; a register dependency orders only the register use, §9.7.18.6.4.5): the state loads before `STATE_INP_READY`, the K·S loads before `Y_INP_READY`, the U loads before `U_INP_READY`, the final-state loads before the deallocation. MK reports each site (controls); upstream Racecheck and Synccheck do not.
2. **V and w stages rewritten by TMA after CG1's `ldmatrix` reads** (change 3). §9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence". Upstream Racecheck reports the V-stage race (CG1's read, the TMA warp's write) on the original on every small frontier where a row's first chunk is no state chunk; where it is one (`pairwise_00`, `02`, `04`, `06`, `08`, `ring_wrap_init_ckpt_one_cta`) it reports the K-state GEMM's read of K_DECAY and CG0's rewrite, the pair the checker does not report.
3. **Scheduler slot release by an elected lane** (change 4): `elect.sync` (§9.7.14.15) orders no memory; `bar.warp.sync` (§9.7.14.2) "also guarantee[s] memory ordering among threads participating in barrier". MK reports it on `pairwise_00` (control `sched_no_warp_sync`).
4. **The diagonal GEMMs and the state update are no pipelined pair** (change 5): eight M128 N16 GEMMs into STATE columns `16·k`, then, without a wait, the M128 N128 state update accumulating into STATE (§9.7.18.6.2: only "tcgen05.mma.cta_group::N -> tcgen05.mma.cta_group::N (same N and accumulator, shape and kind)" execute in issue order). MK reports it on `ring_wrap_one_cta` and `ring_wrap_init_ckpt_one_cta` (control `state_update_no_diag_wait`).

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, load about 250). Upstream Racecheck and Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program (`mk.lowering.lower`), one launch at a time: the prologue on its inputs, then the main kernel on the prologue's work rows (captured from an MK run of the prologue) and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes them. The prologues are clean on both. The large frontiers were not run upstream.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| pairwise_00 | clean 4.3 s | Racecheck error (K_DECAY), Synccheck clean | clean, clean |
| pairwise_01 | clean 9.2 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_02 | clean 11.6 s | Racecheck error (K_DECAY), Synccheck clean | clean, clean |
| pairwise_03 | clean 1.5 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_04 | clean 1.9 s | Racecheck error (K_DECAY), Synccheck clean | clean, clean |
| pairwise_05 | clean 2.1 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_06 | clean 2.2 s | Racecheck error (K_DECAY), Synccheck clean | clean, clean |
| pairwise_07 | clean 2.4 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_08 | clean 12.1 s | Racecheck error (K_DECAY), Synccheck clean | clean, clean |
| pairwise_09 | clean 2.6 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_10 | clean 2.3 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_11 | clean 8.9 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_12 | clean 2.4 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| pairwise_13 | clean 2.9 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| ring_wrap_one_cta | clean 7.9 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| ring_wrap_init_ckpt_one_cta | clean 5.7 s | Racecheck error (K_DECAY), Synccheck clean | clean, clean |
| full_tiles | clean 2.0 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| sort_64_rows | clean 6.5 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| over_capacity_direct | clean 14.4 s | Racecheck error (V stage), Synccheck clean | clean, clean |
| large_b4_s2048_h8_16cta_nostate | clean 65.0 s | not run | not run |
| large_b4_s2048_h8_16cta_state | clean 66.0 s | not run | not run |
| large_b1_s8192_h4_4cta_nostate | clean 104.7 s | not run | not run |

## Soundness controls

96 cells across 89 controls, each the expected `error` (`faults-2026-11-20T080411`):

- **Every repair and port difference undone:** the CG1 `wait::ld`s and `fence::before`s (seed and recurrent `STATE_INP_READY`, `STATE_READ`, `Y_INP_READY`, `U_INP_READY`, final state, `TMEM_DONE`); `fence=False` on the `K_STATE_READY`, `U_ACC_READY`, `STATE_INP_READY`, `Y_INP_READY`, `U_INP_READY` and `STATE_READ` takes; the V/w proxy fence; the scheduler `__syncwarp`; the TCGEN warp's `DIAG_DONE` wait.
- **Every link's take and give removed:** 26 links; the TMA warp's raw-ring waits and arming/payload gives as one site each.
- **The original's own synchronization removed:** the publication fences (`DECAY_READY`, `DIAG_READY`, `TINV_READY`, three checkpoint stagings); the Y, UP and STATE_INP `wait::st`; the checkpoint loads' `wait::ld`; both `wait_group.read`; the raw and checkpoint tensormap acquires; CG0's `bar.sync 1+g` and row barrier; the zero fill's barrier; the sort's and the key reduction's `__syncthreads`.

Controls MK accepts are not kept (plan.md, known gaps):

- **The seed's first `wait::st`.** MK is right here: `tcgen05.st -> tcgen05.ld` of the same warp is a pipelined pair.

## Checker cost

`COST_CASES` (`perf_b4_s{2048,4096,8192}_h64_nostate`'s per-CTA work on 16 CTAs), count-only, unpinned: MK 31.4 / 67.9 / 121.0 s, exponents 1.11 and 0.83; no counted term. The large frontiers take 65-105 s.

## GPU

KCoral (B200), `gpu-2026-11-20T083926`: correct 40/40 (the 22 frontiers on their checker configurations and the 18 benchmark rows, byte for byte). Performance, the 18 `BENCH_CONFIGS` rows: geometric mean 0.998, maximum 1.013 (`perf_b1_s8192_h64_nostate`), none over 1.03.

Two repair placements were chosen by a bisect of `--variant`s on `perf_b1_s8192_h64` (`original.py` as the variant: 1.000):

| Placement | nostate | state |
|---|---:|---:|
| Fence before `V_DONE`/`W_DONE`, `DIAG_DONE` wait after `U_INP_READY` | 1.111 | 1.073 |
| Final: `DIAG_DONE` wait before `U_INP_READY`, V/w fence and arrives after `Y_INP_READY` | 1.013 | 0.969 |

| Row | Original (µs) | Port (µs) | Ratio | Noise |
|---|---:|---:|---:|---:|
| perf_b4_s2048_h64_nostate | 323.8 | 324.8 | 1.003 | 1.000 |
| perf_b4_s4096_h64_nostate | 642.3 | 643.2 | 1.001 | 1.000 |
| perf_b4_s8192_h64_nostate | 1288.4 | 1289.3 | 1.001 | 1.000 |
| perf_b4_s16384_h64_nostate | 2590.5 | 2593.0 | 1.001 | 1.000 |
| perf_b4_s32768_h64_nostate | 5213.0 | 5214.0 | 1.000 | 1.000 |
| perf_b1_s8192_h64_nostate | 517.2 | 523.7 | 1.013 | 1.000 |
| perf_b2_s8192_h64_nostate | 579.1 | 581.1 | 1.003 | 1.000 |
| perf_b8_s8192_h64_nostate | 2479.2 | 2502.2 | 1.009 | 1.002 |
| perf_b16_s8192_h64_nostate | 4881.2 | 4802.6 | 0.984 | 1.000 |
| perf_b4_s2048_h64_state | 337.1 | 336.4 | 0.998 | 1.001 |
| perf_b4_s4096_h64_state | 658.6 | 657.9 | 0.999 | 1.000 |
| perf_b4_s8192_h64_state | 1303.0 | 1301.4 | 0.999 | 1.000 |
| perf_b4_s16384_h64_state | 2602.8 | 2599.0 | 0.999 | 0.999 |
| perf_b4_s32768_h64_state | 5242.0 | 5229.7 | 0.998 | 1.000 |
| perf_b1_s8192_h64_state | 555.2 | 538.9 | 0.971 | 1.000 |
| perf_b2_s8192_h64_state | 584.5 | 588.2 | 1.006 | 1.000 |
| perf_b8_s8192_h64_state | 2509.7 | 2507.2 | 0.999 | 1.003 |
| perf_b16_s8192_h64_state | 4924.8 | 4856.1 | 0.986 | 0.998 |
