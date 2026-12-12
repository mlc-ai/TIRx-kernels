# Report: cuDNN SM100 KDA FP16/BF16 backward port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_kda_bprop_f16/` from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_kda_bprop_f16`; the rows are in [report.csv](report.csv). Every case is the ordered launch sequence (prologue, main). The port follows [cudnn_sm100_gdn_prefill_f16](../cudnn_sm100_gdn_prefill_f16/report.md) where the change is the same (plan.md, change numbering).

## Differences from the original

The prologue is the original with task markers. The main kernel's generated CUDA differs from the original's by plan.md's changes:

- `tcgen05.fence::after_thread_sync` after the waits that observe a commit or another thread's `tcgen05.ld/st` (one after waits back to back; none after the MMA warp's `776` wait, whose next DSTATE access follows the next chunk's `384` fence) (change 1);
- `tcgen05.fence::before_thread_sync` before CG0's `320` and `384` arrives and CG2's `416`, `312`, `352` arrives (change 2), and before CG1's `432`, `440`, `632`, `448`, `664` and `776` arrives (change 3);
- `fence.proxy.async.shared::cta` before CG0's `176` arrive (change 14);
- `__syncwarp()` before each consumer's elected `856` arrive (change 7);
- `776` skipped on both sides for a row of no chunks (change 11);
- the epilogue also waits `456` and super MMA also waits `632`, both phases already complete (change 12, port difference);
- the MMA warp waits its own `256` commit between the N=16 block-diagonal MMAs and the N=128 dstate MMA (change 13);
- the zero fill's `__syncthreads()` as `bar.sync 0, 512`; empty marker-only `if` blocks.

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences** (changes 1-3). PTX 9.5 §9.7.18.6.4.2: "As tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed"; §9.7.18.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the instructions' completion before synchronizing with the consumer threads". MK reports each site (controls); upstream Racecheck and Synccheck do not model these fences.
2. **Checkpoint stage rewritten by TMA after CG0's generic read** (change 14). §9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence". Upstream Racecheck reports it on the original ("no generic->async proxy bridge").
3. **Scheduler slot release by an elected lane** (change 7). `elect.sync` (§9.7.14.15) orders no memory; `bar.warp.sync` (§9.7.14.2) "also guarantee[s] memory ordering among threads participating in barrier". MK reports it (control `sched_no_warp_sync` on `dynamic_many_rows`).
4. **`776` two phases ahead** (change 11). After a row with chunks, a row with none lets CG1 arrive twice with no MMA-warp wait between; §9.7.14.16.19: `try_wait` is "valid only for: the current incomplete phase ... the immediately preceding phase". Upstream Racecheck and Synccheck report `mbarrier_arrive_before_consumption` on `empty_rows_*`.
5. **Block-diagonal MMAs and the dstate MMA not pipelined** (change 13). §9.7.18.6.1 / §9.7.18.6.2: `tcgen05.mma -> tcgen05.mma` is pipelined only with the "same N and accumulator, shape and kind"; the N=16 slices and the N=128 accumulation into DSTATE are unordered.

## Checkers

MK on `program.py` (`check --unpinned`; times unpinned under load), on the checker of main with the tcgen05 and proxy obligations carried across a return to the launch. Upstream Racecheck and Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program (`mk.lowering.lower`), one launch at a time: the prologue on its inputs, then the main kernel on host-ordered work rows and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes them. The prologues are clean on both. The large frontiers were not run upstream. "review" is an uninitialized local-array register read that both the original and the program report.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| basic_2cta | clean 1.4 s | not run | clean, clean |
| tail_2cta | clean 1.6 s | Racecheck error (race), Synccheck review | review, review |
| grouped_2cta | clean 3.0 s | Racecheck error (race), Synccheck clean | clean, clean |
| l2norm_2cta | clean 3.2 s | Racecheck error (race), Synccheck clean | clean, clean |
| safe_gate_2cta | clean 1.5 s | Racecheck error (race), Synccheck clean | clean, clean |
| beta_sigmoid_2cta | clean 3.4 s | Racecheck error (race), Synccheck clean | clean, clean |
| state_2cta | clean 3.1 s | Racecheck error (race), Synccheck clean | clean, clean |
| dynamic_2cta | clean 2.5 s | Racecheck error (race), Synccheck review | review, review |
| order_scratch_2cta | clean 2.4 s | Racecheck error (race), Synccheck review | review, review |
| order_generate_2cta | clean 2.3 s | Racecheck error (race), Synccheck review | review, review |
| empty_rows_state | clean 4.3 s | Racecheck error (race), Synccheck error (arrive before consumption) | clean, clean |
| empty_rows_dynamic | clean 3.9 s | Racecheck error, Synccheck error (arrive before consumption) | clean, clean |
| dynamic_many_rows | clean 2.1 s | Racecheck error (race), Synccheck clean | clean, clean |
| ring_wrap_one_cta | clean 5.2 s | Racecheck error (race), Synccheck clean | clean, clean |
| large_l2_s8192_h1_1cta | clean 203.3 s | not run | not run |
| large_state_s8192_h1_1cta | clean 171.4 s | not run | not run |
| large_dynamic_b2_s2048_h2_2cta | clean 90.7 s | not run | not run |

## Soundness controls

192 cells, each the expected `error`: every repair and port difference undone (the TMEM fences, the proxy fence of change 14, the scheduler `__syncwarp`, `776` after rows of no chunks, the change 12 waits, the change 13 wait); every link's take and give removed; the original's own waits, `wait::ld`/`wait::st`, publication fences, `wait_group.read`, tensormap acquires and barriers removed where the frontiers execute them. Removing four instructions of the original is clean because the PTX text does not need them (plan.md, known gaps): CG2's `wait::ld` after the DK_RESTORE loads and the seed's, CG0's proxy fence before its `80` arrive, CG1's proxy fence before `640`, CG1's first `bar.sync 4` of a chunk.

## Checker cost

`COST_CASES` (one row of 2048, 4096, 8192 tokens on one CTA), count-only, unpinned: MK 10.8 / 21.5 / 45.6 s, exponents 0.99 and 1.09; no counted term.

## GPU

KCoral (B200), `gpu-2026-11-20T175641`: correct 28/28, byte for byte (the 17 frontiers on their checker configurations and the 11 benchmark rows). Performance over the 11 `BENCH_CONFIGS` rows: geometric mean 1.030, maximum 1.044 (`perf_beta_b1_s8192_h16`). Four rows are over 1.03 (1.032-1.044), each confirmed by the full method.

The cost was bisected with `--variant`s on a local B200 (the original as the variant measures 1.000). Removing the repairs one class at a time showed the TMEM fences costing about 2%, the proxy fences about 1% and change 13's wait about 1%. Consolidating CG1's proxy fences into one per chunk was the only placement that gained, and moving the super-MMA and epilogue fences earlier gained nothing. With every repair removed (changes 1-4, 7, 11, 13, 14) the four slow rows measure 1.004-1.014; with change 12's waits also removed they measure 1.004-1.013. The rest of the cost is the repairs that PTX requires; a residual of about 1% is not located (SASS: 48 more instructions, the same registers, no spills). Accepted by the user on 2026-11-20.

| Row | Original (µs) | Port (µs) | Ratio |
|---|---:|---:|---:|
| perf_basic_b1_s2048_h16 | 450.5 | 465.1 | 1.032 |
| perf_tail_b2_ragged_h16 | 1010.4 | 1040.6 | 1.030 |
| perf_grouped_b1_s8192_h64_q64_k16_v32 | 2253.5 | 2345.8 | 1.041 |
| perf_l2_b1_s8192_h16 | 2282.9 | 2345.1 | 1.027 |
| perf_l2_b4_s8192_h64 | 6461.2 | 6580.1 | 1.018 |
| perf_safe_b1_s8192_h16 | 1820.6 | 1881.9 | 1.034 |
| perf_beta_b1_s8192_h16 | 1772.8 | 1850.1 | 1.044 |
| perf_state_b1_s8192_h16 | 1843.5 | 1885.7 | 1.023 |
| perf_dynamic_b4_s2048_h64 | 653.0 | 671.3 | 1.028 |
| perf_order_scratch_b4_s2048_h64 | 1255.4 | 1290.5 | 1.028 |
| perf_order_generate_b4_s2048_h64 | 1254.8 | 1289.8 | 1.028 |
