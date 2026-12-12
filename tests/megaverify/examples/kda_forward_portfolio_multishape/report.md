# Report: KDA forward portfolio migration

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c): `python -m mvtools.example check|faults|cost|gpu
kda_forward_portfolio_multishape` (evidence in `.scratch/example-results/kda_forward_portfolio_multishape/`, summary
in `report.csv`). The checks ran unpinned (`--unpinned`, 16 workers, one frontier at a time) on a shared machine at
load 90-110, so the times are upper bounds.

## Defects of the original

1. **Tensor Memory used after a wait without `tcgen05.fence::after_thread_sync`.** PTX ISA 9.3 §9.7.17.6.4.2: after
   the wait that observes a `tcgen05.commit`, "As `tcgen05.ld` is an asynchronous operation, the instruction
   `tcgen05.fence::after_thread_sync` is needed"; §9.7.17.6.4.4 (non-pipelined, different thread): `mbarrier.try_wait;
   tcgen05.fence::after_thread_sync; tcgen05.mma`. Missing in the chain (state warps after `m_s` and `m_u`, the
   epilogue after `m_o`, the MMA warp after `m_snap`/`m_ofree` and `m_ub`/`m_decay`), the front end (rdo after
   `m_akk` and `m_w1`, mma2 after `m_afree`, mma3 after `m_w1free`) and the packed kernel (rounds after `aa_free`;
   mma_c after `S_ready`, `o_free`, `T_ready`, `g_ready`, `aa_free`). Repair: the fence after each.
2. **Waited `tcgen05.ld`/`st` not fenced before the arrive.** §9.7.17.6.4.4: the producer threads "must explicitly
   wait for the instructions' completion before synchronizing with the consumer threads" (`tcgen05.ld;
   tcgen05.wait::ld; tcgen05.fence::before_thread_sync; mbarrier.arrive`). Missing in the chain (`m_snap`,
   `m_decay`, `m_ub`, `m_ofree`, and the last state loads before the barrier that precedes `tcgen05.dealloc`) and the
   front end (`m_afree`, `m_w1free`, the last W1 readout before the deallocation). Repair:
   `tcgen05.fence::before_thread_sync` before the join that the arrive follows.

Each repair has a control restoring the original's code; MK reports every one. The upstream checkers do not report
them (they model no tcgen05 fence order).

## Differences that are not defects

- Polling: the front's `m_beta`, `m_akk`, `m_w1` (the plain wait in prep, `_slow_wait` in rdo and solve) use the
  plain wait on their one link each.
- One `fence.proxy.async.shared::cta` more in the front's prep group, before its `m_w1` wait: MK counts a lane's
  proxy fence only before the lane's next wait (the source's fence after that wait orders the Q/K stage reads for
  PTX).
- Continuation flags (packed): the additive `Counter` (release-add, acquire poll without `nanosleep`,
  `st.relaxed.gpu` reset) instead of `st.release`, the sleeping poll and a plain reset (impl-contracts §6).
- The split route is checked as the setup's ordered call; on the GPU it runs the setup's schedule (Open).

## Checkers

MK is clean on all 11 frontiers.

| Frontier | Kernel | MK |
|---|---|---|
| split_h8_c3_hpc2_f1 | front (1 CTA, 24 items) + chain (head pairs) | clean 6.1 s |
| split_h8_c6_hpc1_f5 | front (5 CTAs) + chain (one head per CTA) | clean 3.1 s |
| packed_h8_tails_c6 | packed, tail chunks | clean 13.9 s |
| packed_h8_cut_c5 | packed, fp32 continuations | clean 5.7 s |
| packed_h8_lpt_c16 | packed, whole-unit schedule | clean 28.9 s |
| packed_h64_unroll_c8 | packed, `intra_unroll` | clean 14.9 s |
| large_packed_h8_global_c1 | packed, global item words (168 items on one CTA) | clean 148.2 s |
| large_split_h8_c256_hpc2_f8 | split, T = 8192: 256 items per front CTA, 512 per chain CTA | clean 121.9 s |
| large_split_h8_c256_hpc1_f8 | split, T = 8192, one head per chain CTA | clean 100.7 s |
| large_packed_h64_bf16_c9 | packed, bf16 continuations, 64 items per CTA | clean 63.3 s |
| large_packed_h8_lpt_c16 | packed, a 3063-token unit (48 chunks) | clean 42.2 s |

Upstream Racecheck and Synccheck on the original and on the marker-erased program (small frontiers, and the H = 64
bf16 configuration on 38 CTAs): packed clean on both; split: the chain clean, the front `review` on both sides
(only `uninitialized_read` of registers: rdo's select chain reads lanes of `av`/`zv` its warp did not load).

## Controls

181 cells over 180 controls: every wait and arrive of the three kernels removed (the take or give keeps its
arguments and does nothing), the original's proxy and tcgen05 fences removed, every repair undone, the port's own
fence removed. 172 report `error` as expected, the 8 defect controls among them. 9 are clean by design (another
handoff covers what they remove; reasons in `frontier.py`): the chain staging tile's proxy fence (the bulk store's
`wait_group.read` implies the async-to-generic fence, §9.7.9.26.2); the front's `m_gates0` wait and the solver's
`m_beta` wait (they hand over nothing); the front's proxy fence after the K^T stores (the solver's fence after
`m_lready` lies on the relay's path); the packed intra warps' `o_done` wait and proxy fence before `Aqk_s` (the
staging pair arrives through `aqk_stage_free`), prep's `aa_r` wait (kA's read shares arrive through `oi_done`), the
loader's proxy fence before the ring TMA (prep fences before `rfull`), and the head piece's per-thread
`fence.acq_rel.gpu` (bar.sync, then thread 0's fence and release).

## Checker cost

`COST_CASES`, count-only: the split route (H = 8, head pairs, 2 front CTAs) at 8, 16, 32 chunks: MK 2.2, 4.2, 7.8 s
(exponents 0.91, 0.90); the packed kernel (H = 8, sequences of 256/512/1024 and 64 tokens, 5 CTAs): MK 2.5, 3.8,
6.2 s (exponents 0.62, 0.69; `dispatch` alpha 0.78, 0.87). Linear or below in the work.

## GPU

<!-- gpu -->
KCoral (B200, 148 SMs), one request series: every frontier configuration (11, each with its own arguments: front
grid, chain grouping, packed CTA count and schedule) and the 6 `BENCH_CONFIGS` (the setup's arguments) match the
original byte for byte (17/17: output, final state). Split cases run the setup's schedule: one call in stream order,
then the front end and the chain concurrently on two streams; timed under the setup's CUDA graph on the event wall
clock (ours / original, original against itself 0.998-1.003):

| Case | ours (us) | original (us) | ratio |
|---|---:|---:|---:|
| h96_fixed (split) | 386.5 | 379.3 | 1.019 |
| h96_mixed (packed) | 317.6 | 319.2 | 0.995 |
| h96_uniform (packed) | 318.8 | 322.7 | 0.988 |
| h64_fixed (split) | 283.4 | 277.7 | 1.021 |
| h64_mixed (packed) | 214.0 | 214.4 | 0.998 |
| h64_uniform (packed) | 212.7 | 213.1 | 0.998 |

Geometric mean 1.003, maximum 1.021; no case over 3%.
<!-- /gpu -->

## Open

- The split route's concurrency: MK checks the front end and the chain as two ordered launches (the setup's first
  call); the chain's flag poll is Residual, and the cross-kernel flag protocol is not checked as a handoff
  (`check_sequence` models ordered launches only, checker-design "Ordered kernel launches").
- MK counts a lane's proxy fence only before the lane's next wait (`fenced_in_epoch`), stricter than PTX; the port
  executes one extra `fence.proxy.async` per prep item for it. A general rule (a fence by the access's lane after the
  access and before the giver's release) would remove it.
- The H = 64 bf16 continuations have only a large frontier (every H = 64 schedule has at least 448 items).
