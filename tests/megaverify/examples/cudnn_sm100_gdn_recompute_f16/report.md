# Report: cuDNN SM100 GDN FP16/BF16 state recompute port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_gdn_recompute_f16/`
from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_gdn_recompute_f16`; the rows are
in [report.csv](report.csv). Every case is the ordered launch sequence (prologue, main). The port follows
[cudnn_sm100_gdn_prefill_f16](../cudnn_sm100_gdn_prefill_f16/report.md): the same decomposition, links and repairs
where the code is shared.

## Differences from the original

The prologue is the original with task markers. The main kernel's generated CUDA differs from the original's by
plan.md's changes:

- `tcgen05.fence::after_thread_sync` after CG0's `CG0_ACC_READY` wait, CG1's `STATE_ACC_READY`, `K_STATE_READY`,
  `U_ACC_READY` waits and the MMA warp's `CG0_ACC_DONE`, `STATE_INP_READY`, `Y_INP_READY`, `DECAY_U_READY` waits;
- `tcgen05.fence::before_thread_sync` before CG0's `CG0_ACC_DONE` arrive, CG1's `STATE_INP_READY`, `Y_INP_READY`,
  `DECAY_U_READY` and `TMEM_DONE` arrives and after the final-state loads (with `tcgen05.wait::ld`);
  `tcgen05.wait::ld` before `Y_INP_READY` and `DECAY_U_READY`;
- `fence.proxy.async.shared::cta` in CG1 before its `Y_INP_READY` arrive (the V stage);
- `__syncwarp()` before the elected `SCHED_DONE` and `CKPT_READY` arrives;
- the checkpoint bulk stores predicated on the elected lane;
- a `STATE_SCALE_DONE` wait in CG1 after each `STATE_ACC_READY` wait, and in the MMA warp before the empty
  `STATE_ACC_READY` commit of a row with an initial state;
- `cp.async.mbarrier.arrive.noinc.shared::cta` for `.shared`; unused declarations of the checker's shared views.

One of the prefill's changes is not needed here (MK is clean without it on every frontier): the fence before CG1's
end-of-chunk return (CG1 loads none of the TMEM it keeps between chunks).

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences and waits** (plan.md changes 1-3), as in the prefill: no
   `tcgen05.fence::after_thread_sync` after the waits (PTX 9.3 §9.7.17.6.4.2) and, for a thread release, no
   `tcgen05.fence::before_thread_sync` (and for CG1's K·S and U loads no `tcgen05.wait::ld`) before the arrive
   (§9.7.17.6.4.4: "the producer threads that issue the asynchronous tcgen05 instructions must explicitly wait for
   the instructions' completion before synchronizing with the consumer threads"). CG0's KK warps do wait their loads
   before releasing the stage, but do not fence. MK reports each site (controls); upstream Racecheck asks for review
   of TMEM reuse after `tcgen05.ld`.
2. **Proxy race on the V stage** (change 4). The V stage is rewritten by TMA after CG1's `ldmatrix` reads, with no
   proxy fence (§9.7.9.26.2: "Accessing the same memory location across multiple proxies needs a cross-proxy fence").
   Upstream Racecheck reports the V-stage race on the original (CG1's read, the TMA warp's write) on `ring_wrap_one_cta`,
   `pairwise_12` and `split_ckpt64_static`.
3. **Releases by an elected lane** (changes 7, 9), as in the prefill: `elect.sync` (§9.7.14.15) states no memory
   ordering; `bar.warp.sync` (§9.7.14.2) "also guarantee[s] memory ordering among threads participating in
   barrier". MK reports the scheduler race on `pairwise_00` and the checkpoint race on `pairwise_00` and
   `split_ckpt64_static`.
4. **`STATE_ACC_READY` two phases ahead** (change 8), as in the prefill (§9.7.14.16.19: try_wait is "valid only
   for: the current incomplete phase ... the immediately preceding phase"). MK reports it on
   `ring_wrap_init_one_cta` and `pairwise_00`.
5. **Checkpoint stores through an unacquired descriptor** (change 10, new in this kernel). Every epilogue lane issues
   the two checkpoint bulk stores; only the elected lane executed `fence.proxy.tensormap::generic.acquire` on the
   prologue-written descriptor. §8.9.4: the tensormap proxy "is not acquired from generic-proxy at CUDA Kernel start
   and must therefore be acquired explicitly using fence.proxy.tensormap::generic.acquire when needed"; the 32
   copies also write the same bytes unordered. Upstream Racecheck reports it on the original ("TensorMap descriptor
   ... is not acquired by warp 11 lane 1 through program order or synchronization") on every checkpoint frontier;
   MK reports it on `pairwise_00` and `split_ckpt64_static` (control `ckpt_store_all_lanes`). The prefill source
   predicates the same stores on the elected lane; the legacy port of this kernel had made the same repair.

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, with other jobs). Upstream Racecheck and
Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program (`mk.lowering.lower`), one
launch at a time: the prologue on its inputs, then the main kernel on the prologue's work rows (captured from an MK
run of the prologue) and per-sequence descriptors encoded on the host as the prologue's `tensormap.replace` writes
them. The prologues are clean on both.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| pairwise_00 | clean 3.1 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_01 | clean 0.5 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_02 | clean 0.6 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_03 | clean 2.4 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_04 | clean 1.5 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_05 | clean 3.5 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_06 | clean 1.7 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_07 | clean 1.8 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_08 | clean 0.8 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_09 | clean 2.3 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_10 | clean 1.7 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_11 | clean 0.8 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_12 | clean 1.6 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| pairwise_13 | clean 2.4 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| split_ckpt128_dynamic | clean 2.1 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| split_ckpt64_static | clean 2.0 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| ring_wrap_one_cta | clean 3.1 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| ring_wrap_init_one_cta | clean 2.9 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| sort_64_rows | clean 6.7 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| over_capacity_direct | clean 22.6 s | Racecheck error, Synccheck review | Racecheck review, Synccheck review |
| large_b4_s2048_h8_16cta_nostate | clean 24.4 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| large_b4_s2048_h8_16cta_state | clean 24.6 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |
| large_b1_s8192_h4_4cta_nostate | clean 38.0 s | Racecheck error, Synccheck error | Racecheck review, Synccheck review |

On the original, Racecheck stops at the checkpoint store's unacquired descriptor (defect 5), at the V-stage race
(defect 2) on `ring_wrap_one_cta`, `pairwise_12` and `split_ckpt64_static`, and at the `STATE_SCALE_DONE` arrives on
`pairwise_08` and `split_ckpt128_dynamic`; Synccheck at CG1's second `STATE_SCALE_DONE` arrive
(`mbarrier_arrive_before_consumption`, plan.md change 6: a requirement of the checkers, not of PTX), and on
`over_capacity_direct` (one arrive per row) asks only for review. On the marker-erased program Racecheck asks for
review of TMEM reuse after `tcgen05.ld` (it cannot see the register dependency) and Synccheck for review of an
uninitialized shared-memory read: the fused KK's M=128 operand reads the stage's other member box, which no TMA of
the chunk wrote (plan.md, known gaps; the accumulator rows it produces are never read).

## Soundness controls

83 cells, each the expected `error` (`faults-2026-11-20T052705`): every repair and port difference undone (the TMEM
fences and waits of CG0 and CG1, `fence=False` on four TMEM takes, the V proxy fence, the three
`__syncwarp`s, the two `STATE_SCALE_DONE` waits, the `TMEM_DONE` fence, the checkpoint stores issued by every lane);
every link's take and every link's give removed (20 links); the inverse's last `bar.sync 2`, the sort's and the key
reduction's `__syncthreads`; the source's publication fences (T_inv, both checkpoint stagings), the KK loads'
`wait::ld`, the STATE_INP, Y and DECAY_U `wait::st`, the checkpoint's `wait_group.read`, the K/V and checkpoint
tensormap acquires. Controls MK accepts are not kept (plan.md, known gaps): the inverse's first `bar.sync 2`.

## Checker cost

`COST_CASES` (`perf_b4_s{2048,4096,8192}_h64`'s per-CTA work on 16 CTAs), count-only, unpinned: MK 8.6 / 16.3 /
25.2 s, exponents 0.91 and 0.63; no counted term. The large frontiers take 24-38 s.

## GPU

KCoral (B200), `gpu-2026-11-20T053435`: correct 41/41 (the 23 frontiers on their checker configurations and the 18
benchmark rows, byte for byte). Performance, the 18 `BENCH_CONFIGS` rows: geometric mean 1.010, maximum 1.016
(`perf_b1_s8192_h64_state`), none over 1.03.

| Row | Original (µs) | Port (µs) | Ratio | Noise |
|---|---:|---:|---:|---:|
| perf_b4_s2048_h64_nostate | 148.2 | 149.3 | 1.007 | 1.000 |
| perf_b4_s4096_h64_nostate | 283.5 | 285.8 | 1.008 | 1.000 |
| perf_b4_s8192_h64_nostate | 555.0 | 559.5 | 1.008 | 1.000 |
| perf_b4_s16384_h64_nostate | 1099.3 | 1108.6 | 1.009 | 1.000 |
| perf_b4_s32768_h64_nostate | 2196.4 | 2218.0 | 1.010 | 1.000 |
| perf_b1_s8192_h64_nostate | 262.7 | 266.6 | 1.015 | 1.000 |
| perf_b2_s8192_h64_nostate | 279.6 | 282.4 | 1.010 | 1.000 |
| perf_b8_s8192_h64_nostate | 1108.0 | 1116.7 | 1.008 | 1.000 |
| perf_b16_s8192_h64_nostate | 2016.3 | 2019.3 | 1.002 | 1.002 |
| perf_b4_s2048_h64_state | 155.7 | 157.2 | 1.010 | 1.000 |
| perf_b4_s4096_h64_state | 289.0 | 291.9 | 1.010 | 1.000 |
| perf_b4_s8192_h64_state | 556.2 | 562.2 | 1.011 | 1.000 |
| perf_b4_s16384_h64_state | 1092.8 | 1104.7 | 1.011 | 1.000 |
| perf_b4_s32768_h64_state | 2171.9 | 2195.1 | 1.011 | 1.000 |
| perf_b1_s8192_h64_state | 259.6 | 263.7 | 1.016 | 1.000 |
| perf_b2_s8192_h64_state | 279.3 | 282.7 | 1.012 | 1.000 |
| perf_b8_s8192_h64_state | 1108.1 | 1120.3 | 1.011 | 1.000 |
| perf_b16_s8192_h64_state | 2013.8 | 2036.1 | 1.011 | 1.000 |
