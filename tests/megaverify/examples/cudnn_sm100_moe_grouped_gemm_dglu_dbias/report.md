# Report: MoE grouped GEMM dGLU+dBias port

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/cudnn_sm100_moe_grouped_gemm_dglu_dbias/`
from `python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_moe_grouped_gemm_dglu_dbias`; the
rows are in [report.csv](report.csv).

## Differences from the original

The generated CUDA (compared after renaming registers) differs from the original's only in the synchronization:

- the look-ahead `mbarrier.try_wait.parity.acquire.cta` probes of the TMA and MMA warps are gone; every
  `ab_pipe.empty` / `ab_pipe.full` wait is the unconditional loop of the same `try_wait` (one more poll where the
  probe would have succeeded);
- the thread arrives on `tile_pipe`, `c_pipe.empty` spell the arrival count (`mbarrier.arrive.shared.b64 _, [a], 1`);
- the repairs: `tcgen05.fence::after_thread_sync` after the `acc_pipe.full` and `acc_pipe.empty` waits; every
  epilogue lane's `tcgen05.wait::ld; tcgen05.fence::before_thread_sync; __syncwarp` before the elected
  `acc_pipe.empty` arrive; with CTA pairs that arrive and the MMA's wait are `.relaxed.cluster`, and so are the
  `tmem_dealloc` handshake's arrive and wait; with discrete weights `fence.proxy.tensormap::generic.acquire.gpu` on
  the expert's descriptor once per record in the TMA warp; with the dynamic scheduler on a cluster the slot release
  is `mbarrier.arrive.release.cluster` and the leader's wait `try_wait.parity.acquire.cluster`, and the leader
  waits for the last release phase before it exits;
- the record counters of the task items are register increments no instruction reads (dead code).

The original's arithmetic, indexing, statement order, launch geometry and schedule are unchanged.

## Defects of the original

All five are in the cuDNN Frontend source the original ports (`grouped/dglu/moe_grouped_gemm_dglu_dbias.py`,
`grouped/moe_persistent_scheduler.py` at aded9909): its epilogue calls `acc_pipeline.consumer_release` after the
TMEM loads with no `fence_view_async_tmem_load` or tcgen05 fence, `_cluster_consumer_release` arrives on the
leader's `cluster_pipeline` empty barrier with the CTA-scope default and nothing waits for the last such phase, and
the TMA warp loads through the workspace descriptor with no tensormap acquire.

1. **The accumulator's release** (PTX ISA 9.3 §9.7.17.6.4.5: "to enforce such memory orderings and avoiding
   anti-dependency hazards around `tcgen05.ld`, `tcgen05.wait::ld` must be used"; §9.7.17.6.4.4 fences; §8.7 scope).
   With two accumulator stages, a CTA's third record makes the MMA overwrite the columns the epilogue loaded. Upstream
   Racecheck reports it on the original wherever a CTA reuses a stage (verdict review: "add tcgen05.wait::ld before
   reusing the TMEM lifetime") and is clean on the marker-erased program; Synccheck is clean on both.
2. **The TMEM deallocation handshake** across a CTA pair is `.release.cta` / `.acquire.cta` (§8.7, §9.7.17.7.1).
   MK reports it (M-life); the upstream checkers do not model scope.
3. **The helper-written TensorMap** (§8.9.4: the tensormap proxy "is not acquired from generic-proxy at CUDA Kernel
   start and must therefore be acquired explicitly using `fence.proxy.tensormap::generic.acquire`"). MK, on the
   ordered (helper, main) sequence, reports the TMA's descriptor read without the acquire. The upstream checkers run
   one launch and are not run on these frontiers.
4. **The dynamic scheduler's slot release** with clusters: a peer reads the ticket the leader `st.async`-ed into
   its slot, arrives `.release.cta` on the leader's barrier, and the leader waits `.acquire.cta` before writing the
   slot again (§8.7). MK reports the peer's read unordered with the next write; upstream Racecheck is clean on the
   original (no scope model).
5. **The scheduler's teardown**: the peers' last arrivals on the leader's `sched_pipe.empty` are never waited for, so
   the leader CTA may exit first (§2.2.2: "the peer CTA hasn't exited before completing the shared memory
   operation"). MK reports it (M-life).

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, with other jobs on the machine). Upstream Racecheck
and Synccheck (`tirx_harness`, by hand) on `original.py` and on the marker-erased program.

| Frontiers | MK | Upstream on the original | Upstream on the erased program |
|---|---|---|---|
| 42 `CONFIGS` (release grids) | clean, 2.0-22 s | not run | not run |
| 5 persistent dense (`static_dense_t128_c1x1`, `_pair_c2x1`, `_mcast_c2x4`, `dynamic_dense_one_cta`, `_c1x8`) | clean, 2.6-19 s | racecheck review, synccheck clean | clean |
| 3 persistent discrete (ordered launches) | clean, 3.6-17 s | not run (one launch only) | not run |
| `perf00_e4` (static dense pairs) | clean, 23 s | not run | not run |
| `perf01_e4` (dynamic dense, 2x8) | clean, 92 s | not run | not run |
| `perf02_e4` (static discrete, 2x2; ordered launches) | clean, 25 s | not run | not run |
| `perf03_e4` (128x64 tiles, 7 records per CTA) | clean, 69 s | racecheck review | racecheck clean |
| `perf08_e4` (dynamic dense, 1x8) | clean, 53 s | not run | not run |

## Controls

`faults`: 38/38 as expected (26 controls).

| Control | Frontiers | MK |
|---|---|---|
| no `tcgen05.wait::ld`, no `fence::before_thread_sync`, no `__syncwarp` before the accumulator release | t128, pair | error (TMEM read unordered with the next MMA) |
| `acc_empty` at CTA scope | pair, discrete pair | error (M-scope) |
| no `fence::after_thread_sync` after `acc_full` / after `acc_empty` | t128, pair | error (M-tcgen) |
| dealloc handshake arrive at CTA scope; no dealloc wait | pair | error (M-life) |
| no tensormap acquire | discrete pair, dynamic discrete | error (descriptor not acquired) |
| scheduler slot release at CTA scope; no scheduler tail | dynamic c1x8, dynamic discrete | error (slot race; M-life) |
| `ab_empty` commits without `cta_group=2` | pair | error |
| no `tile_pipe` empty / full wait; no `ab_pipe` empty / full wait; no `acc_pipe` empty / full wait; no `c_pipe` empty / full wait | t128 (pair, multicast) | error |
| no `__syncwarp` or no proxy fence before the C slot release | t128 | error |
| no D staging read wait, no staging barrier, no store proxy fence, no dbias transpose barrier | t128 | error |

## Checker cost

`cost` (count-only) along the benchmark sweep `sweep00_e4` (N 4096, K 2048, static dense CTA pairs on 74 clusters):
2048 -> 4096 -> 8192 tokens, 4.1 M -> 8.0 M -> 15.9 M dispatches (exponent 0.97, 0.99: linear in the work); MK
20 -> 33 -> 45 s unpinned (exponent 0.77, 0.42). No term grows faster than the dispatches. `--times` was not run
(the machine was never below the quiet-load limit); the coordinator times pinned.

## GPU

<!-- gpu -->
KCoral (B200), 2026-11-19: every GPU case (55 frontiers and the 43 timed `BENCH_CONFIGS`, 93 distinct) correct.
`D` is byte for byte equal to the original's on every case. `dprob` and `dbias` are sums of `red.global.add` from
several CTAs in hardware order: where an element receives at most two reductions (0 + a + b) they are compared byte
for byte (39 cases, all three outputs exact); where it receives more, the original against itself differs too
(`perf00_e4`: `dprob` by 7.6e-6, `dbias` by 0.125; `perf07_e8`: `dprob` by 4.6e-5, measured on the local B200), and
ours agrees with the original within 1e-4 of the largest `dprob` (relative 1e-4) and within the original's own
`dbias` tolerance (`data._DBIAS_RTOL`, `data._dbias_atol`) (54 cases). Timed (43 `BENCH_CONFIGS`), ours / original: geometric mean 0.997,
range 0.978-1.021 (original against itself 0.969-1.022), none over 3%.
<!-- /gpu -->
