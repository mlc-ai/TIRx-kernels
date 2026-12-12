# Report: MoE block-scaled grouped GEMM dGLU+dBias port

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence:
`.scratch/example-results/cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias/` from `python -m mvtools.example
{check --unpinned, faults --unpinned, cost, gpu} cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias`; the rows are in
[report.csv](report.csv).

## Differences from the original

The generated CUDA (compared with every numbered identifier masked, `perf00_e4`) differs from the original's only in
the synchronization:

- the look-ahead `mbarrier.try_wait.parity.acquire.cta` probes of the TMA and MMA warps are gone; every
  `ab_pipe.empty` / `ab_pipe.full` wait is the unconditional loop of the same `try_wait` (one more poll where the
  probe would have succeeded);
- the thread arrives on `tile_pipe` and `c_pipe.empty` spell the arrival count (`mbarrier.arrive.shared.b64 _, [a], 1`);
- the repairs: `tcgen05.fence::after_thread_sync` after the `acc_pipe.full` and `acc_pipe.empty` waits; every
  epilogue lane's `tcgen05.fence::before_thread_sync; __syncwarp` after the existing `tcgen05.wait::ld` at the
  early-release subtile, before the elected `acc_pipe.empty` arrive; with CTA pairs that arrive and the MMA's wait
  are `.relaxed.cluster`, and so are the `tmem_dealloc` handshake's arrive and wait; every epilogue lane's
  `tcgen05.wait::ld; tcgen05.fence::before_thread_sync` once before the closing `bar.sync 2`; with discrete weights
  `fence.proxy.tensormap::generic.acquire.gpu` on the expert's B and SFB descriptors once per record in the TMA warp;
  with the dynamic scheduler on a cluster the slot release is `mbarrier.arrive.release.cluster` and the leader's wait
  `try_wait.parity.acquire.cluster`, and the leader waits for the last release phase before it exits;
- the record counters of the task items are register increments no instruction reads, and the launch take of the
  scale-factor columns leaves an empty `if` on the pair-leader test (dead code).

The original's arithmetic, indexing, statement order, launch geometry and schedule are unchanged.

## Defects of the original

The cuDNN Frontend source the original ports (`grouped/dglu/moe_blockscaled_grouped_gemm_dglu_dbias.py`) has the same
code at 1 and 6 (`fence_view_async_tmem_load()` then `elect_one(): acc_pipeline.consumer_release(...)`;
`tmem.relinquish_alloc_permit(); epilog_sync_barrier.arrive_and_wait(); tmem.free(...)`); 2-5 are the scheduler and
deallocation code the non-blockscaled sibling shares.

1. **The accumulator's early release** (PTX ISA 9.3 §9.7.17.6.4.4, the canonical pattern for a different thread:
   `tcgen05.ld; tcgen05.wait::ld; tcgen05.fence::before_thread_sync; mbarrier.arrive.relaxed.cluster`; §8.7 scope).
   The lanes wait for their loads but do not fence them before the elected lane's arrive, and nothing fences the
   MMA's and the epilogue's waits. MK reports the epilogue's loads of the shared columns `[overlap, 256)` unordered
   with the next record's MMA into them; with CTA pairs it reports the CTA-scope arrive (M-scope).
2. **The TMEM deallocation handshake** across a CTA pair is `.release.cta` / `.acquire.cta` (§8.7, §9.7.17.7.1).
   MK reports it (M-life).
3. **The helper-written TensorMaps** (§8.9.4: the tensormap proxy "is not acquired from generic-proxy at CUDA Kernel
   start and must therefore be acquired explicitly using `fence.proxy.tensormap::generic.acquire`"). MK, on the
   ordered (helper, main) sequence, reports the B and the SFB descriptor reads without the acquire.
4. **The dynamic scheduler's slot release** with clusters is `.release.cta` on the leader's barrier against the
   leader's `.acquire.cta` (§8.7). MK reports the peer's slot read unordered with the next `st.async`.
5. **The scheduler's teardown**: the peers' last arrivals on the leader's `sched_pipe.empty` are never waited for, so
   the leader CTA may exit first (§2.2.2). MK reports it (M-life) on the 1x4 cluster; on a cluster that is one CTA
   pair the TMEM deallocation handshake orders it.
6. **TMEM deallocated after the last record's loads** with no `tcgen05.wait::ld` and no
   `tcgen05.fence::before_thread_sync` (§9.7.17.6.4.5: "to enforce such memory orderings and avoiding
   anti-dependency hazards around `tcgen05.ld`, `tcgen05.wait::ld` must be used"; §9.7.17.7.1 for `cta_group::2`).
   The release is mid-record, so the remaining subtiles' loads of the last record are covered by no release. MK
   reports the deallocation before their completion (M-life).

Upstream Racecheck and Synccheck (`tirx_harness`, by hand, one launch) are clean on the original and on the
marker-erased program on `persistent_static_dense_fp4_t128_c1x1`, `persistent_static_dense_fp8_pair_c2x1` and
`persistent_dynamic_dense_c1x4` (the main launch alone: the helper only zeroes the counter): they model neither the
tcgen05 fences, nor mbarrier scopes, nor deallocation and exit order. All six defects are reported by MK only.

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, with other jobs on the machine).

| Frontiers | MK |
|---|---|
| 52 `CONFIGS` (release grids) | clean, 2.0-14.8 s |
| 4 persistent dense (`static_dense_fp4_t128_c1x1`, `static_dense_fp8_pair_c2x1`, `dynamic_dense_one_cta`, `dynamic_dense_c1x4`) | clean, 2.0-22 s |
| 3 persistent discrete (ordered launches: `static_discrete_mcast_c2x4`, `static_discrete_pair_c2x2`, `dynamic_discrete_pair_c2x1`) | clean, 17-70 s |
| `perf00_e4` (static dense pairs, output quantization) | clean, 63 s |
| `perf01_e4` (static discrete 1x4; ordered launches) | clean, 74 s |
| `perf02_e4` (FP4 static discrete 2x1; ordered launches) | clean, 60 s |
| `perf05_e4` (single CTAs on 148 clusters, n-major B) | clean, 70 s |
| `perf10_e4` (dynamic dense 2x4) | clean, 59 s |
| `sweep00_e4_t4096_n4096_k2048` (static dense pairs, 3-4 records per cluster) | clean, 72 s |

## Controls

`faults`: 40/40 as expected (27 controls).

| Control | Frontiers | MK |
|---|---|---|
| no `fence::before_thread_sync` before the early release; no `__syncwarp` before it | t128, pair | error (shared-column loads unordered with the next MMA) |
| no `tcgen05.wait::ld` before the early release (the original's) | t128, pair | error |
| `acc_empty` at CTA scope | pair, discrete pair 2x2 | error (M-scope) |
| no `fence::after_thread_sync` after `acc_full` / after `acc_empty` | t128, pair | error (M-tcgen) |
| no teardown `wait::ld` + `fence::before_thread_sync` | t128, pair | error (M-life) |
| dealloc handshake arrive at CTA scope; no dealloc wait | pair | error (M-life) |
| no B tensormap acquire; no SFB tensormap acquire | discrete 2x4, dynamic discrete pair | error (descriptor not acquired) |
| scheduler slot release at CTA scope | dynamic 1x4, dynamic discrete pair | error (slot race) |
| no scheduler tail | dynamic 1x4 | error (M-life) |
| `ab_empty` commits without `cta_group=2` | pair | error |
| no `tile_pipe` empty / full wait; no `ab_pipe` empty / full wait; no `acc_pipe` empty / full wait; no `c_pipe` empty / full wait | t128 (pair, multicast) | error |
| no `__syncwarp` or no proxy fence before the C slot release | t128 | error |
| no D staging read wait, no staging barrier, no store proxy fence | t128 | error |

## Checker cost

`cost` (count-only) along the benchmark sweep `sweep00_e4` (N 4096, K 2048, static dense CTA pairs on 74 clusters):
2048 -> 4096 -> 8192 tokens, 4.0 M -> 7.8 M -> 15.5 M dispatches (exponent 0.97, 0.99: linear in the work); MK
16 -> 27 -> 39 s unpinned (exponent 0.72, 0.53). No term grows faster than the dispatches. `--times` was not run
(the coordinator times pinned).

## GPU

KCoral (B200), 2026-11-19: every GPU case (65 frontiers and the 49 timed `BENCH_CONFIGS`, 108 distinct) correct.
`D_row`, `D_col`, `SFD_row`, `SFD_col` and `amax` are byte for byte equal to the original's on every case. `dprob`
and `dbias` are sums of `red.global.add` from several CTAs in hardware order: where an element receives at most two
reductions they are byte for byte equal; where it receives more, the original against itself differs too (local
B200, five runs each, `perf00/01/02/05_e4`: `dprob` by at most 0.0625 of 5.2e5, 2 FP32 ulps; `dbias` by 2048 of
2.8e5, 1 BF16 ulp), the port differs from the original by no more than that, and the GPU test holds it within
relative 1e-4 of the largest `dprob` and the original's own `dbias` tolerance (plan.md, GPU comparison). Timed (49
`BENCH_CONFIGS`), ours / original: geometric mean 0.999, range 0.977-1.017 (original against itself 0.974-1.016),
none over 3%.
