# Report: FP16/BF16 GEMM migration

The checks for [plan.md](plan.md), run with the standalone-TIRx toolchain pinned in `toolchain.toml`
(2026-11-08). The evidence JSON files are in `.scratch/migration-results/gemm/`, written by
`python -m mvtools.accept gemm`.

## Equivalence with the accepted port

The old toolchain compiled the accepted `examples/gemm` (`afb2675`) and the new toolchain compiled this
migration, both to CUDA, for the overlap (fp16 256×1024×768) and no-overlap (bf16 512×4096×320) shapes:

- **Original:** the original's instruction stream (builtin calls in order) is identical to the old original's.
- **Port:** the port's stream is identical to the old port's except for CTA 0's `expect_tx` arrival on its own
  `smem_full` barrier.
  - The pinned original addresses that barrier through its cluster remote view, with no `mapa`.
  - The old port applied `mapa` to rank 0.
  - Only CTA 0 executes this arrival, so both spell the same address.

The CLC response consumers inline the library's `consume()`/`consume_wg()` with their `sched_arr`/`sched_fin`
handoffs declared (Nov 19; before, `consume()` was called as the old port did). The response read is bridged by
`fence.proxy.async.shared::cta` inside `query_cancel_first_ctaid_x`, and the `sched_fin` give carries that
bridge to CTA 0.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `overlap` and `no_overlap` | pass (the approved cluster-scope CLC/TMEM ordering repairs) |

## Checkers

| Frontier | mkcheck | upstream racecheck (original) | upstream synccheck (original) |
|---|---|---|---|
| overlap_clc_sms2 | clean 6.3 s | clean | clean |
| no_overlap_clc_sms2 | clean 9.9 s | clean | clean |
| grid148_sms148 | clean 10.4 s | clean | clean |

## Soundness controls

| Injected change | Frontier | mkcheck |
|---|---|---|
| CTA 0 skips the final scheduler wait | overlap_clc_sms2 | error |
| CTA 0 skips the final scheduler wait | no_overlap_clc_sms2 | clean: its cluster barrier orders teardown |
| `tmem_empty` without `tmem=True` | both | error |
| no `tcgen05.wait::ld` in the overlap epilogue | overlap_clc_sms2 | error |
| no peer TMEM teardown handshake | overlap_clc_sms2 | error |
| no per-lane `fence::before_thread_sync` before the overlap `tmem_empty` give | overlap_clc_sms2 | error: M-tcgen |
| `sched_fin` link at `.cta` scope (the source's arrive) | both | error: M-scope |
| CLC workers `reset()` instead of `init(bx // 2)` | grid148_sms148 | error |

The `fence::before_thread_sync` control expected two source matches, but the overlap path has one. It is
corrected to one.

## GPU correctness

<!-- gpu -->
`tests/examples/test_gemm.py --full` ran on local B200 GPU 3 (CUDA 13.4) on 2026-11-08: 27 passed. Each case
runs the port twice on fresh outputs and compares it byte for byte with the original. The cases are every
`original.CONFIGS` shape, the 148-CTA grid, and the benchmark shapes.
<!-- /gpu -->
