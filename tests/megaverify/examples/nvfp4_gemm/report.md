# Report: NVFP4 GEMM port

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/nvfp4_gemm/` from
`python -m mvtools.example {check --unpinned, faults, cost, gpu} nvfp4_gemm`; the rows are in
[report.csv](report.csv).

## Differences from the original

The generated CUDA differs from the original's only in the synchronization:

- the leader's arming arrive of `tile_full_bar` / `scale_full_bar` is the contract's
  `mapa.shared::cluster.u32` + `mbarrier.arrive.expect_tx.shared::cluster.b64`, after the TMA issues instead of
  before them (the phase needs that arrival either way; same byte count);
- the MMA's wait on `tmem_pipe.empty` is a `try_wait.parity.relaxed.cluster` loop; it and the epilogue's
  `tmem_pipe.full` wait are followed by `tcgen05.fence::after_thread_sync`;
- the accumulator release: every epilogue thread's `tcgen05.fence::before_thread_sync` before the next existing
  `warpgroup_sync(1)`, after it the first thread's `fence::after_thread_sync; fence::before_thread_sync;
  mbarrier.arrive.relaxed.cluster.shared::cluster.b64` (was `mbarrier.arrive.shared::cluster.b64` before that
  barrier, or right after warp 4's own `wait::ld` with the overlapped epilogue);
- the teardown arrive on the peer's `tmem_finished` is `mbarrier.arrive.relaxed.cluster.b64` (was
  `mbarrier.arrive.b64`).

## Defects of the original

The original is a native TIRx kernel (FlashInfer and cuBLASLt are only its benchmark references), so there is no
upstream source to compare.

1. **The accumulator's release** (plan.md). With one TMEM stage the pair's next MMA overwrites the columns the
   epilogues read. The first epilogue thread releases them before warps 5-7 have finished their `tcgen05.ld`
   (without the overlapped epilogue it arrives before the `warpgroup_sync(1)` that joins them; with it, right after
   its own `wait::ld`, §9.7.17.8.5), with no tcgen05 fences around the handoff (PTX ISA 9.3 §9.7.17.6.4.4) and, from
   CTA 1, a `.release.cta` arrive that does not synchronize with CTA 0's `.acquire.cta` wait (§8.7). Upstream
   Racecheck reports the TMEM race on the original at every frontier where a cluster reuses the accumulator (all
   small ones, 4096^3, 8192^3); Synccheck, without the overlapped epilogue, reports a `tmem_pipe.full` wait
   overtaken by the next generation. Both are clean on the marker-erased program.
2. **The teardown handshake.** Before the pair's collective `tcgen05.dealloc.cta_group::2`, each CTA's warp 4
   arrives on the peer's `tmem_finished` with `.release.cta`. §9.7.17.7.1: "issuing warp and peer CTA warp must
   synchronize Tensor Memory accesses before attempting to collectively deallocate"; a CTA-scope arrive does not
   synchronize with the other CTA's `.acquire.cluster` wait (§8.7). MK reports it (M-life); upstream does not.

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, with other jobs). Upstream Racecheck and
Synccheck (`tirx_harness`, run by hand) on `original.py` and on the marker-erased program.

| Frontier | MK | Upstream on the original | Upstream on the erased program |
|---|---|---|---|
| like1024_sms2 | clean | racecheck error | clean |
| like2048_sms2 | clean | racecheck error | clean |
| like4096_sms2 | clean | racecheck error, synccheck error | clean |
| like8192_sms4 | clean | racecheck error, synccheck error | clean |
| like16384_sms4 | clean | racecheck error, synccheck error | clean |
| default_sms2 | clean | racecheck error | clean |
| like1024_sms10_uneven | clean | racecheck error | clean |
| 1024x1024x1024 | clean 0.8 s | clean (one tile per cluster) | clean |
| 2048x2048x2048 | clean 4.7 s | clean (one tile per cluster) | clean |
| 4096x4096x4096 | clean 15 s | racecheck error, synccheck error | clean |
| 8192x8192x8192 | clean 52 s | racecheck error, synccheck error | racecheck clean, synccheck incomplete |

The small frontiers are every configuration of the original (`TIRX_CONFIGS` and the default) at 512 x 512 x 1536 on
one or two clusters (2-8 tiles per cluster, 6 K tiles over 4-5 stages: every stage and the accumulator reused) and
one uneven schedule (5 clusters, 12 tiles). 16384^3 was clean but took 275-324 s unpinned, over the 300 s limit;
it is not a frontier (its configuration is `like16384_sms4`'s) and is compared and timed on the GPU.

## Controls

`faults`: 30/30 as expected.

| Control | Frontiers | MK |
|---|---|---|
| release at the original's place (overlap), fences kept | like1024, like2048 | error |
| release before the barrier (no overlap) | like4096, like8192 | error |
| no `before_thread_sync` before the barrier (overlap / no overlap) | 3 / 2 frontiers | error |
| `tmem_empty` at CTA scope | like2048, like4096 | error (M-scope) |
| no `after_thread_sync` after `tmem_full` / after `tmem_empty` | like2048, like4096 | error (M-tcgen) |
| teardown arrive at CTA scope | like2048, like4096 | error (M-life) |
| no `smem_free` wait (A/B loader / scale loader) | like2048 / like1024, like2048 | error |
| no `scale_full` / `tile_full` wait | like1024, like2048 / like2048 | error |
| no output-ring read wait, no staging barrier, no store proxy fence | like2048, like4096, like8192 | error |
| no teardown wait | like2048, like4096 | error |

On the erased program, upstream Racecheck also reports the release at the original's place, the missing
`before_thread_sync` and the MMA's missing `after_thread_sync`, and, without the first thread's two fences after
the barrier, the relayed release; it does not report the CTA scopes or the epilogue's `after_thread_sync`.

## Checker cost

`cost` (count-only) along M = N = K at the original's shapes and grids: dispatches 1024 -> 2048 -> 4096 -> 8192 grow
with exponent 1.69, 2.19, 2.73 (the work grows as size^3 over grids of 64, 128, 148, 148 CTAs); MK time with
0.90-2.54, below the dispatches' growth except at the smallest step; 8.8 M dispatches at 8192^3. No term grows faster
than the dispatches.

## GPU

<!-- gpu -->
KCoral (B200), 2026-11-19: every GPU case (7 small, 4 large frontiers and 16384^3) byte for byte equal to the
original, output starting at 0xA5. Timed (`CONFIGS`), ours / original: 1024^3 1.004, 2048^3 0.999, 4096^3 0.998,
8192^3 1.000, 16384^3 1.000; geometric mean 1.000, maximum 1.004, none over 3%.
<!-- /gpu -->
