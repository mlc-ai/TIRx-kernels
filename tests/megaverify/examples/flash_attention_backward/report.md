# Report: FlashAttention backward SM100 (two-CTA) port

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/flash_attention_backward/` from
`python -m mvtools.example {check --unpinned, faults, cost, gpu} flash_attention_backward`; the rows are in
[report.csv](report.csv). plan.md was edited after these runs (the cost table's KCoral numbers and one Known gap, no
program or frontier change); the unified acceptance re-runs them.

## Differences from the original

plan.md changes 1-6. Changes 1, 2, 3 (the cross-CTA scope of the dS exchange and the early rewrite of `dS_send`) and 6
repair defects of the original; change 4 and the structure of change 3 (own rows to `wg02mma`, `wg02mma` counting 4,
the `send_free` barrier released by the idle warp 15) are port differences.

## Defects of the original

1. **No tcgen05 fences** around the Tensor Memory handoffs (PTX ISA 9.3 §9.7.17.6.4.2: "the instruction
   `tcgen05.fence::after_thread_sync` is needed"; §9.7.17.6.3).
2. **CTA-scope arrives and waits across the CTA pair** on the leader's `strip_ready`, `wg02mma_tmem`,
   `s_tmem_consumed`, `dq_tmem_free` (§9.7.14.16.16, §9.7.14.16.19: the scope defaults to `.cta`; §8.7, §8.7.1).
3. **The dS exchange**: the relays' CTA-scope arrives on the leader's `wg02mma` (same text), through which CTA 0 also
   learns that its copy has read `dS_send` before rewriting it (§9.7.9.26.1: "modifying the source memory location ...
   before the asynchronous operation completes, exhibits undefined behavior").
4. **The deallocation's pair handshake at CTA scope** (§9.7.17.7.1: "issuing warp and peer CTA warp must synchronize
   Tensor Memory accesses before attempting to collectively deallocate").

Upstream Racecheck and Synccheck report none of them on the original (s512_h1, preprocess, cast all clean).

## Checkers

MK on `program.py` (`check --unpinned`): all 10 frontiers clean, the slowest 166.7 s.

| Frontiers | MK |
|---|---|
| core: s512_h1, s512_h1_causal, b2_h2_s256 (causal and not) | clean |
| preprocess and cast, small | clean |
| large: b1_s2048_h16 causal, b1_h1_s8192 (64 Q tiles a cluster), preprocess and cast at b4_s8192_h16 | clean, at most 166.7 s |

Upstream on the marker-erased program: preprocess and cast clean; the core `incomplete` (NumSim does not support
the `fence.release.sync_restrict` helper of the `shared=True` links), recorded in `expected_verdicts`.

## Controls

`faults`: 76/76 as expected: each repair undone, each link's take removed, each wait, barrier, fence and
`tcgen05.wait` of the original removed where the frontiers execute it, global memory declared one row short; for
change 3's structure: the relay at CTA scope, `send_free` at CTA scope, no `send_free` wait, no idle-warp wait, one
`wg02mma` arrival missing.

## Checker cost

`COST_CASES`, Q tiles a cluster at S 512, 1024, 2048 (one head): dispatches grow with alpha about 1.95 (the work
itself grows as S^2); MK time with exponents 0.70-0.88.

## GPU

<!-- gpu -->
KCoral (B200): every GPU case correct (17: the 10 frontiers and the 7 `CONFIGS` rows); dQ and its accumulator within
the original's own run-to-run spread (one fp16 step: several clusters reduce-add in hardware order), everything else
byte for byte. The original as the variant: geometric mean 1.003, maximum 1.009.

| Row | ours / original |
|---|---:|
| b1_s2048_h16_causal | 1.004 |
| b1_s4096_h16_causal | 0.999 |
| b2_s4096_h16_causal | 0.998 |
| b1_s8192_h16_causal | 0.996 |
| b1_s8192_h16_noncausal | 1.022 |
| b4_s8192_h16_causal | 1.000 |
| b4_s8192_h16_noncausal | 1.021 |

Geometric mean 1.006, maximum 1.022, none over 3%. The remaining cost is change 2's cluster-scope Tensor Memory
waits (about 1.5%, spinning recovers about 1%), the own-rows arrives (about 0.8%), `send_free` (about 0.6%) and the
relays (about 0.2%) (local bisect, plan.md).
<!-- /gpu -->
