# Report: cuDNN SM100 GDN2 BF16 backward port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0, TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_gdn2_bprop_f16/` from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_gdn2_bprop_f16`; the rows are in [report.csv](report.csv). Every case is the ordered launch sequence (prologue, main). The port follows the GDN2 engine of [cudnn_sm100_gdn2_recompute_f16](../cudnn_sm100_gdn2_recompute_f16/report.md) and the backward pattern of `cudnn_sm100_gdn_bprop_f16` (shares relayed through a role that waits, two-reader done barriers, and the two `[shared]` MK commits it brings).

## Differences from the original

The prologue's generated CUDA equals the original's. The main kernel's differs by plan.md's changes:

- `tcgen05.fence::after_thread_sync` after 22 waits that observe a commit or another thread's `tcgen05.ld/st` (one fence where a later fenced wait precedes the next TMEM access);
- `tcgen05.fence::before_thread_sync` before 13 arrives (14 with the dstate seed): CG0's `QK_RAW_READY` and `STATE_CG0_DONE`, CG2's `STATE_INP_CG2_DONE`, `DQK_ACC_DONE` and `QK_RAW_DONE`, and CG1's `Y_INP_READY`, `DU_INP_READY`, `U_SMEM_READY`, `NEG_DY_INP_READY`, `DSTATE_INP_READY` (restage and seed) and `DSTATE0_ACC_STORED`;
- `fence.proxy.async.shared::cta` in the TMA warp after its two STATE waits;
- `__syncwarp()` before each consumer's elected `SCHED_DONE` arrive (dynamic scheduler), and before CG1's DY share goes back to its launcher at a chunk's end;
- in hd chunks, the TCGEN warp's wait of its own `DU_ACC_READY` phase before G6;
- `DSTATE0_ACC_STORED` arrived and waited only after rows with chunks;
- the zero fill's `__syncthreads()` as `bar.sync 0, 512`, and unused declarations of the checker's shared views.

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences** (plan.md change 1). No `tcgen05.fence::after_thread_sync` follows the waits that observe a commit or another thread's `tcgen05.ld/st`. PTX 9.5 §9.7.18.6.4.2: "As tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed". CG0, CG1 and CG2 also hand TMEM on without `tcgen05.fence::before_thread_sync`. §9.7.18.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the instructions' completion before synchronizing with the consumer threads". MK reports each site (controls); upstream Racecheck and Synccheck do not.
2. **STATE rewritten by TMA after CG0's `ld.shared` reads** (change 3). §9.7.10.28.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence". Upstream Racecheck reports it on the original on every small frontier except `over_capacity_direct`, where it stops at defect 5 first ("no generic->async proxy bridge", CG0's read and the TMA warp's write of STATE).
3. **Scheduler slot release by an elected lane** (change 4). `elect.sync` (§9.7.15.15) orders no memory; `bar.warp.sync` (§9.7.15.2) "also guarantee memory ordering among threads participating in barrier". MK reports it on `sort_64_rows` (control `sched_warp_sync`).
4. **The diagonal GEMMs and the dstate GEMM are no pipelined pair** (change 5). Eight M128 N16 GEMMs write DSTATE columns `16·k`; then, without a wait, the M128 N128 G6 writes DSTATE. §9.7.18.6.2: "The asynchronous tcgen05 operations may execute and complete in a different order than they were issued", except the listed pairs of the same N, accumulator and shape. MK reports it on `ring_wrap_one_cta` (control `dstate_update_no_diag_wait`).
5. **`DSTATE0_ACC_STORED` phases ahead** (change 7). CG1 arrives it after every row and waits nothing in a row without chunks. It can therefore complete two phases before the TCGEN warp's parity wait of the first. §9.7.15.16.19: "The test_wait and try_wait operations are valid only for : the current incomplete phase, for which waitComplete returns False. the immediately preceding phase, for which waitComplete returns True."
   - Upstream Synccheck reports it on the original on `ring_wrap_one_cta`, `ring_wrap_state_one_cta` and `over_capacity_direct` ("next-generation arrive attempted ... before generation 1 was consumed", barrier byte 840). Racecheck stops at it on `over_capacity_direct`.
   - On a B200 the original does not finish `over_capacity_direct`, which has about 500 rows without chunks per CTA: 3 of 3 runs on a local GPU were stopped by a 300 s timeout, and on KCoral it exceeded the request budget. The program finishes it in 0.3 s. That frontier is therefore no GPU case (`gpu_skip`).

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, machine load 150-280). Upstream Racecheck and Synccheck (`tirx_harness`, run by hand) ran on `original.py` and on the marker-erased program (`mk.lowering.lower`), one launch at a time: first the prologue on its inputs, then the main kernel on host-ordered work rows and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes them. The prologues are clean on both. The large frontiers were not run upstream. "review" is a read of an uninitialized register (a local array, "materialized with zero") on the original and the erased program alike.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| basic | clean 18.7 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| tail | clean 17.7 s | Racecheck error (STATE), Synccheck review | review, review |
| grouped | clean 19.1 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| l2norm | clean 42.9 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| safe_gate | clean 22.2 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| beta_sigmoid | clean 24.9 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| state | clean 20.9 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| dynamic | clean 18.9 s | Racecheck error (STATE), Synccheck review | review, review |
| order_scratch | clean 17.6 s | Racecheck error (STATE), Synccheck review | review, review |
| order_generate | clean 16.8 s | Racecheck error (STATE), Synccheck review | review, review |
| ring_wrap_one_cta | clean 19.3 s | Racecheck error (STATE), Synccheck error (DSTATE0 generation) | clean, clean |
| ring_wrap_state_one_cta | clean 21.5 s | Racecheck error (STATE), Synccheck error (DSTATE0 generation) | clean, clean |
| dynamic_two_cta | clean 24.4 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| sort_64_rows | clean 106.0 s | Racecheck error (STATE), Synccheck clean | clean, clean |
| over_capacity_direct | clean 63.7 s | Racecheck error (DSTATE0 generation), Synccheck error (DSTATE0 generation) | clean, clean |
| large_l2_b4_s2048_h2_4cta | clean 926.2 s | not run | not run |
| large_dynamic_b4_s2048_h2_4cta | clean 960.3 s | not run | not run |
| large_l2_b1_s8192_h1_1cta | clean 1854.0 s | not run | not run |
| large_state_b1_s8192_h1_1cta | clean 1826.6 s | not run | not run |

The large frontiers carry the benchmark's per-CTA work: two rows of 128 chunks, or one row of 512 chunks. Their unpinned times under this load are over the 300 s limit. On a less loaded machine the b4_s2048 pair took 372 and 392 s. MK's time follows one CTA's work, so fewer CTAs do not shorten it (plan.md, known gaps).

## Soundness controls

224 cells across 224 controls, each the expected `error` (`faults-2026-11-20T162918`):

- **Every repair and port difference undone:**
  - the TMA STATE proxy fence;
  - the 12 `tcgen05.fence::before_thread_sync`;
  - `fence=False` on 16 `tmem` takes;
  - the scheduler `__syncwarp` and the DY-share `__syncwarp`;
  - the TCGEN warp's `DU_ACC_READY` wait (change 5);
  - `DSTATE0_ACC_STORED` arrived and waited after every row, as the original does (change 7).
- **Every link's take and give removed:** the takes of all 67 links; the gives of 60 links; the TMA warp's raw-ring arming and payload gives as one site each.
- **The original's own synchronization removed:**
  - the 17 publication proxy fences;
  - 15 `tcgen05.wait::ld/st`;
  - the four TMEM-mailbox `bar.sync 3`, CG0's `bar.sync 1`, CG2's two L2-norm `bar.sync 2`, and CG1's `bar.sync 4`;
  - the ticket `__syncwarp`;
  - the six `wait_group.read`;
  - the raw and output tensormap acquires;
  - the zero fill's barrier;
  - the prologue's three `__syncthreads`.

Controls MK accepts are not kept (plan.md, known gaps):

- CG0's proxy fence before its `GATE_DONE` arrive: CG2's fence before its own `GATE_DONE` arrive comes after CG0's writes, which CG2 observes on `K_DECAY_INV_READY`.
- CG2's `tcgen05.wait::ld`s where another wait of the same loads precedes the release.
- The seed's and restage's DSTATE_INPUT re-read waits. §9.7.18.6.4.5: "an intra-thread ordering through true register dependency will be respected"; the next TMEM write is the warp's own `tcgen05.st`.
- The prologue's `fence.proxy.tensormap::generic.release.gpu`: MK orders every proxy at the launch boundary, so these fences are not checked.

## Checker cost

`COST_CASES` (`perf_l2_b4_s{2048,4096,8192}_h64`'s per-CTA work on 16 CTAs), count-only, unpinned: MK 160.9 / 327.0 / 599.9 s, exponents 1.02 and 0.88; no counted term. The large frontiers take 926-1854 s unpinned (see Checkers).

## GPU

KCoral (B200), `gpu-2026-11-20T160140`: correct 37/37, byte for byte. These are the 18 frontiers on their checker configurations and the 19 benchmark rows; `over_capacity_direct` is excluded because the original hangs there (defect 5). Performance over the 19 `BENCH_CONFIGS` rows: geometric mean 1.014, maximum 1.021 (`perf_dynamic_b4_s2048_h64`), none over 1.03. An earlier run, before the redundant tcgen05 fences were dropped, measured geometric mean 1.019 and maximum 1.024.

| Row | Original (µs) | Port (µs) | Ratio |
|---|---:|---:|---:|
| perf_basic_b1_s2048_h16 | 507.1 | 515.0 | 1.016 |
| perf_tail_b2_ragged_h16 | 1148.4 | 1164.9 | 1.014 |
| perf_grouped_b1_s8192_hq64_hk16_hv16 | 2562.4 | 2609.8 | 1.018 |
| perf_l2_b1_s8192_h16 | 2420.0 | 2462.5 | 1.018 |
| perf_l2_b4_s8192_h64 | 6857.5 | 6943.9 | 1.013 |
| perf_safe_b1_s8192_h16 | 2015.8 | 2049.3 | 1.017 |
| perf_beta_b1_s8192_h16 | 2149.2 | 2168.3 | 1.009 |
| perf_state_b1_s8192_h16 | 2005.8 | 2033.9 | 1.014 |
| perf_dynamic_b4_s2048_h64 | 1432.0 | 1462.5 | 1.021 |
| perf_order_scratch_b4_s2048_h64 | 1434.8 | 1455.0 | 1.014 |
| perf_order_generate_b4_s2048_h64 | 1438.9 | 1459.1 | 1.014 |
| perf_l2_b4_s2048_h64 | 1724.0 | 1744.8 | 1.012 |
| perf_l2_b4_s4096_h64 | 3437.0 | 3483.4 | 1.013 |
| perf_l2_b4_s16384_h64 | 13699.6 | 13869.9 | 1.012 |
| perf_l2_b4_s32768_h64 | 27387.8 | 27721.0 | 1.012 |
| perf_l2_b1_s8192_h64 | 3101.5 | 3136.2 | 1.011 |
| perf_l2_b2_s8192_h64 | 3431.9 | 3474.1 | 1.012 |
| perf_l2_b8_s8192_h64 | 12389.1 | 12530.7 | 1.011 |
| perf_l2_b16_s8192_h64 | 23984.3 | 24276.9 | 1.012 |
