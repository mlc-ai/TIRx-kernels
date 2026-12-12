# Report: cuDNN SM100 GDN2 FP16/BF16 prefill port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0, TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_gdn2_prefill_f16/` from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_gdn2_prefill_f16`; the rows are in [report.csv](report.csv). Every case is the ordered launch sequence (prologue, main). The port follows [cudnn_sm100_gdn_prefill_f16](../cudnn_sm100_gdn_prefill_f16/report.md) (plan.md, relation).

## Differences from the original

The prologue is the original with task markers. The main kernel's generated CUDA differs from the original's by plan.md's changes:

- `tcgen05.fence::after_thread_sync` after CG1's `K_STATE_READY`, `U_ACC_READY`, `O_ACC_READY`, `RESTORE_DONE` waits and the TCGEN warp's `STATE_INP_READY`, `STATE_READ`, `Y_INP_READY`, `U_INP_READY`, `QSTATE_DONE` waits; `tcgen05.fence::before_thread_sync` before CG1's arrives that release TMEM (change 1);
- `fence.proxy.async.shared::cta` in the TMA warp's elected lane after its `V_DONE` and `W_DONE` waits (change 3);
- `__syncwarp()` before each consumer's elected `SCHED_DONE` arrive (change 4);
- in state chunks, the TCGEN warp's wait of its own `DIAG_DONE` phase right before the `U_INP_READY` wait (change 5);
- the zero fill's `__syncthreads()` as `bar.sync 0, 512`; an empty `if (threadIdx.x == 0) {}` for the launch's init gives; CG0's four marker-only registers (dead code).

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences** (plan.md change 1). PTX 9.5 §9.7.18.6.4.2: "As tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed"; §9.7.18.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the instructions' completion before synchronizing with the consumer threads". MK reports each site (controls); upstream Racecheck and Synccheck do not model these fences.
2. **V and w stages rewritten by TMA after CG1's `ldmatrix` reads** (change 3). §9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence". Upstream Racecheck reports the race between CG1 and the TMA warp on the original on the small frontiers where it does not first report CG0's rewrite after the TCGEN warp's read (CG0 / TCGEN below), except `over_capacity_direct`.
3. **Scheduler slot release by an elected lane** (change 4). `elect.sync` (§9.7.14.15) orders no memory; `bar.warp.sync` (§9.7.14.2) "also guarantee[s] memory ordering among threads participating in barrier". MK reports it (control `sched_no_warp_sync` on `pairwise_00`).

## Checkers

MK on `program.py` (`check --unpinned`; times unpinned under load). The small frontiers were rechecked on the checker of main 4c18def3 (the tcgen05 and proxy obligations carried across a return to the launch); the large ones are from the full check before that rebase (the program is unchanged). Upstream Racecheck and Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program (`mk.lowering.lower`), one launch at a time: the prologue on its inputs, then the main kernel on host-ordered work rows and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes them. The prologues are clean on both. The large frontiers were not run upstream.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| pairwise_00 | clean 5.1 s | Racecheck error (CG0 / TCGEN), Synccheck clean | clean, clean |
| pairwise_01 | clean 1.5 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| pairwise_02 | clean 1.7 s | Racecheck error (CG0 / TCGEN), Synccheck clean | clean, clean |
| pairwise_03 | clean 3.8 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| pairwise_04 | clean 4.9 s | Racecheck error (CG0 / TCGEN), Synccheck clean | clean, clean |
| pairwise_05 | clean 3.7 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| pairwise_06 | clean 3.6 s | Racecheck error (CG0 / TCGEN), Synccheck clean | clean, clean |
| pairwise_07 | clean 3.7 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| pairwise_08 | clean 1.5 s | Racecheck error (CG0 / TCGEN), Synccheck clean | clean, clean |
| pairwise_09 | clean 3.7 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| pairwise_10 | clean 3.0 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| pairwise_11 | clean 1.3 s | not run | clean, clean |
| pairwise_12 | clean 3.4 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| pairwise_13 | clean 3.1 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| two_chunk_rows | clean 1.5 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| ring_wrap_one_cta | clean 7.9 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| ring_wrap_init_ckpt_one_cta | clean 7.8 s | Racecheck error (CG0 / TCGEN), Synccheck clean | clean, clean |
| unpeeled_ckpt | clean 1.8 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| unpeeled_ckpt_init | clean 2.3 s | Racecheck error (CG0 / TCGEN), Synccheck clean | clean, clean |
| full_tiles | clean 1.9 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| sort_64_rows | clean 11.8 s | Racecheck error (CG1 / TMA), Synccheck clean | clean, clean |
| over_capacity_direct | clean 18.7 s | clean, clean | clean, clean |
| large_b4_s2048_h8_16cta_nostate | clean 70.6 s | not run | not run |
| large_b4_s2048_h8_16cta_state | clean 74.9 s | not run | not run |
| large_b1_s8192_h4_4cta_nostate | clean 121.8 s | not run | not run |

## Soundness controls

109 cells, each the expected `error`: every repair and port difference undone (the TMEM fences, the proxy fence of change 3, the scheduler `__syncwarp`, the `DIAG_DONE` wait); every link's take and give removed; the original's own waits, `wait::ld`/`wait::st`, publication fences, `wait_group.read`, tensormap acquires and barriers removed where the frontiers execute them.

## Checker cost

`COST_CASES` (`perf_b4_s{2048,4096,8192}_h64_nostate`'s per-CTA work on 16 CTAs), count-only, unpinned: MK 30.1 / 51.8 / 95.9 s, exponents 0.78 and 0.89; no counted term.

## GPU

KCoral (B200), `gpu-2026-11-20T140333` and two single-row requests for the rows that do not fit a chunk (`T140423`, `T140512`): correct 43/43, byte for byte (the 25 frontiers on their checker configurations and the 18 benchmark rows). Performance over the 18 `BENCH_CONFIGS` rows: geometric mean 1.014, maximum 1.035 (`perf_b4_s8192_h64_nostate`). Five rows without state are over 1.03 (1.030-1.035), each confirmed by the full method.

The cost was bisected with `--variant`s (plan.md, known gaps): all repairs removed measures 0.997; the scaffolding markers, change 5 and the TMEM fences cost nothing; the cost is the proxy fences of change 2 (CG0's two about 2%, warps 12 and 15 about 0.7%), which PTX requires after the waits and which have no other placement. Accepted by the user on 2026-11-20.

| Row | Original (µs) | Port (µs) | Ratio |
|---|---:|---:|---:|
| perf_b4_s2048_h64_nostate | 243.7 | 251.2 | 1.030 |
| perf_b4_s4096_h64_nostate | 467.1 | 481.6 | 1.031 |
| perf_b4_s8192_h64_nostate | 954.0 | 987.7 | 1.035 |
| perf_b4_s16384_h64_nostate | 1943.7 | 1985.0 | 1.021 |
| perf_b4_s32768_h64_nostate | 3716.8 | 3751.2 | 1.009 |
| perf_b1_s8192_h64_nostate | 456.0 | 471.1 | 1.033 |
| perf_b2_s8192_h64_nostate | 458.7 | 473.4 | 1.032 |
| perf_b8_s8192_h64_nostate | 1949.5 | 1992.4 | 1.022 |
| perf_b16_s8192_h64_nostate | 3675.6 | 3745.0 | 1.019 |
| perf_b4_s2048_h64_state | 376.8 | 378.2 | 1.004 |
| perf_b4_s4096_h64_state | 739.7 | 738.9 | 0.999 |
| perf_b4_s8192_h64_state | 1485.0 | 1478.3 | 0.995 |
| perf_b4_s16384_h64_state | 2962.9 | 2955.0 | 0.997 |
| perf_b4_s32768_h64_state | 5975.2 | 5969.0 | 0.999 |
| perf_b1_s8192_h64_state | 622.4 | 631.3 | 1.014 |
| perf_b2_s8192_h64_state | 711.8 | 720.6 | 1.012 |
| perf_b8_s8192_h64_state | 3003.3 | 3001.5 | 0.999 |
| perf_b16_s8192_h64_state | 5559.2 | 5560.4 | 1.000 |
