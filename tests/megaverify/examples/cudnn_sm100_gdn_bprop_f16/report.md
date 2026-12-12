# Report: cuDNN SM100 GDN FP16/BF16 backward port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_gdn_bprop_f16/` from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_gdn_bprop_f16`; the rows are in [report.csv](report.csv). Every case is the ordered launch sequence (prologue, main). The port follows [cudnn_sm100_gdn_prefill_f16](../cudnn_sm100_gdn_prefill_f16/report.md) (change numbering) and shares its backward pattern with [cudnn_sm100_gdn2_bprop_f16](../cudnn_sm100_gdn2_bprop_f16/report.md).

## Differences from the original

The prologue is the original with task markers. The main kernel's generated CUDA differs from the original's by plan.md's changes:

- `tcgen05.fence::after_thread_sync` after every wait that observes a commit or another thread's `tcgen05.ld/st` (change 1);
- `tcgen05.wait::ld` / `tcgen05.fence::before_thread_sync` before CG0's and CG1's TMEM releases (changes 2, 3);
- `fence.proxy.async.shared::cta` in CG1 before the `Q_CG1_DONE` arrive (change 4);
- `__syncwarp()` before the elected `SCHED_DONE` arrive (change 7);
- CG0's dot-product loads predicated on the condition the source uses for the result (change 11, port difference);
- `bar.sync 5, 128` before CG1's packed-dstate staging (change 12);
- `STATE_DOT_DONE` arrived only in the chunks where CG1 waits it (change 13, port difference);
- the zero fill's `__syncthreads()` as `bar.sync 0, 512`; empty marker-only `if` blocks.

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences** (change 1). PTX 9.5 §9.7.18.6.4.2: "As tcgen05.ld is an asynchronous operation, the instruction tcgen05.fence::after_thread_sync is needed". MK reports each site (controls); upstream Racecheck and Synccheck do not model these fences.
2. **CG0's and CG1's TMEM releases without `tcgen05.wait::ld` and `tcgen05.fence::before_thread_sync`** (changes 2, 3). §9.7.18.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for the instructions' completion before synchronizing with the consumer threads"; §9.7.18.6.4.5: a register dependency does not order the load's access.
3. **Proxy race** (change 4): the Q stage rewritten by TMA after CG1's `ldmatrix` reads. §9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence". Upstream Racecheck reports the Q-stage race on the original ("no generic->async proxy bridge").
4. **Scheduler slot release by an elected lane** (change 7). `elect.sync` (§9.7.14.15) orders no memory; `bar.warp.sync` (§9.7.14.2) "also guarantee[s] memory ordering among threads participating in barrier".
5. **CG1's dQ·Q partials overwritten without a join** (change 12). Threads 0-63 read the partials in DSTATE smem; threads 0-7 then write the packed dstate there with no CG1 join between: §8.7.1 / §8.9.5, conflicting accesses not related in causality order are a data race.

## Checkers

MK on `program.py` (`check --unpinned`; times unpinned under load) on the checker of main with the tcgen05 and proxy obligations carried across a return to the launch. The small frontiers were rechecked on the final program; the large ones are from the check before the last edit (the removed `TMEM_DONE` fences, plan.md change 2), the program otherwise unchanged. Upstream Racecheck and Synccheck (`tirx_harness`, run by hand, one launch at a time; plan.md known gaps) on a subset of the small frontiers: on the original, Racecheck error (the Q-stage race) on `ring_wrap_one_cta` and `dynamic_uneven`, Synccheck error on the `STATE_DOT_DONE` generations (change 13) and review on `basic_bf16_full` (the never-loaded checkpoint read, change 11); on the marker-erased program, Racecheck review (TMEM reuse after `tcgen05.ld`, which it cannot see ordered) and Synccheck clean. The prologues are clean on both.

| Frontier | MK |
|---|---|
| basic_bf16_full | clean 2.2 s |
| basic_fp16_full | clean 3.0 s |
| beta_sigmoid | clean 6.4 s |
| initial_state_only | clean 6.5 s |
| order_scratch | clean 8.7 s |
| order_generate | clean 8.7 s |
| raw_gate | clean 8.8 s |
| final_state_only | clean 9.0 s |
| int64_cu | clean 8.9 s |
| dynamic_scheduler | clean 9.2 s |
| state_io | clean 10.8 s |
| safe_gate | clean 11.5 s |
| nondefault_scale | clean 11.8 s |
| tail_zero | clean 15.3 s |
| split_scratch | clean 16.0 s |
| split_dstate_dynamic | clean 23.0 s |
| strong_decay_ragged | clean 29.7 s |
| dynamic_uneven | clean 34.2 s |
| ring_wrap_one_cta | clean 43.4 s |
| ring_wrap_state_one_cta | clean 44.0 s |
| gqa | clean 47.8 s |
| gva | clean 48.3 s |
| over_capacity_direct | clean 56.1 s |
| sort_64_rows | clean 57.9 s |
| multi_tile | clean 267.6 s |
| large_b4_s2048_h8_16cta | clean 242.7 s |
| large_dynamic_b4_s2048_h8_16cta | clean 254.7 s |
| large_b1_s8192_h4_4cta | clean 634.2 s |
| large_state_b1_s8192_h4_4cta | clean 627.4 s |

Several small frontiers are over 30 s and the two `b1_s8192` large ones over 300 s under this load (unpinned); the frontier re-organisation and the pinned acceptance run settle their tiers.

## Soundness controls

179 cells, each the expected `error`: every repair and port difference undone, every link's take and give removed, and the original's own waits, `wait::ld`/`wait::st`, publication fences, barriers and tensormap acquires removed where the frontiers execute them. The two `tcgen05.fence::before_thread_sync` before `TMEM_DONE` were dropped with their controls: the last release fence precedes `TMEM_DONE` with no TMEM access between (§9.7.18.6.3), as in gdn2_bprop.

## Checker cost

`COST_CASES` (`perf_b4_s{2048,4096,8192}_h64`'s per-CTA work on 16 CTAs), count-only, unpinned: exponents 1.02 and 0.71; no counted term. Measured before the last edit (two teardown fences), which does not change the counted work.

## GPU

KCoral (B200), `gpu-2026-11-20T190649`: correct 50/50, byte for byte (the 29 frontiers on their checker configurations and the 21 benchmark rows). Performance over the 21 `BENCH_CONFIGS` rows: geometric mean 1.013, maximum 1.024 (`perf_gqa_b1_s8192_hq64_hk16_hv16`), none over 1.03.

| Row | Original (µs) | Port (µs) | Ratio |
|---|---:|---:|---:|
| perf_basic_b1_s2048_h16 | 178.5 | 181.0 | 1.014 |
| perf_basic_b1_s8192_h16 | 689.0 | 698.8 | 1.014 |
| perf_fp16_b1_s8192_h16 | 693.7 | 705.6 | 1.017 |
| perf_ragged_b3_h16 | 346.8 | 352.4 | 1.016 |
| perf_gqa_b1_s8192_hq64_hk16_hv16 | 694.5 | 710.9 | 1.024 |
| perf_gva_b1_s8192_hq16_hk16_hv64 | 710.0 | 715.5 | 1.008 |
| perf_safe_b1_s8192_h16 | 686.2 | 696.1 | 1.014 |
| perf_beta_b1_s8192_h16 | 673.1 | 686.1 | 1.019 |
| perf_state_b1_s8192_h16 | 710.6 | 706.4 | 0.994 |
| perf_dynamic_b4_s2048_h64 | 413.3 | 416.4 | 1.007 |
| perf_order_scratch_b4_s2048_h64 | 415.5 | 420.9 | 1.013 |
| perf_order_generate_b4_s2048_h64 | 415.0 | 420.3 | 1.013 |
| perf_b4_s2048_h64 | 415.3 | 419.4 | 1.010 |
| perf_b4_s4096_h64 | 817.7 | 828.2 | 1.013 |
| perf_b4_s8192_h64 | 1623.8 | 1646.3 | 1.014 |
| perf_b4_s16384_h64 | 3228.5 | 3276.0 | 1.015 |
| perf_b4_s32768_h64 | 6451.5 | 6541.0 | 1.014 |
| perf_b1_s8192_h64 | 700.8 | 711.0 | 1.015 |
| perf_b2_s8192_h64 | 796.4 | 811.0 | 1.018 |
| perf_b8_s8192_h64 | 4393.6 | 4465.1 | 1.016 |
| perf_b16_s8192_h64 | 8804.1 | 8944.6 | 1.016 |
