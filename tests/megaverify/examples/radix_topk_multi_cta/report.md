# Report: multi-CTA radix top-k migration

The checks for [plan.md](plan.md), run with the standalone-TIRx toolchain pinned in `toolchain.toml`
(2026-11-08). The evidence JSON files are in `.scratch/migration-results/radix_topk_multi_cta/`, written by
`python -m mvtools.accept radix_topk_multi_cta`.

## Equivalence with the accepted port

Both toolchains compiled the original and the port to CUDA:

- the old toolchain the accepted `examples/radix_topk_multi_cta` at `afb2675`;
- the new toolchain this migration.

For each frontier configuration we took the lines where the port's CUDA differs from the original's, after
normalizing variable names. The old and new sets are identical for `page_table_det` and `basic_nondet` (63
lines each). For `ragged_mixed` they are identical apart from register numbering and the position of one
common subexpression. The port's instruction stream (builtin calls in order) also equals the old port's.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `page_table_det`, `basic_nondet` | pass (the approved differences of `examples/radix_topk_multi_cta/report.md`) |

## Checkers

| Frontier | mkcheck | upstream racecheck (original) | upstream synccheck (original) |
|---|---|---|---|
| page_table_det | clean 6.6 s | clean | clean |
| basic_nondet | clean 4.9 s | clean | clean |
| ragged_mixed | clean 6.5 s | error: unordered write/write on `out_idx` | clean |
| basic_nondet_rows2 | clean 6.0 s | clean | clean |

The racecheck error on `ragged_mixed` is the original's every-CTA short-row copy, as in the accepted report.
The frontier records it as the original's expected upstream verdict (`expected_verdicts`). mkcheck on the port
must still be clean. With that, `python -m mvtools.accept radix_topk_multi_cta` passes all three stages.

## Soundness controls

| Injected change | Frontier | mkcheck |
|---|---|---|
| every CTA copies a short ragged row (the source) | ragged_mixed | error: APPEND write overlap on `out_idx` |
| no CTA barrier at the end of `equal` | basic_nondet_rows2 | error: the give to the launch does not happen after another lane's access |
| no CTA barrier at the end of `equal` | ragged_mixed | clean: its one long row is followed by no staging |
| no cleanup take before clearing the workspace | ragged_mixed | error: `cleanup` accesses `state` without a declared permission |
| one of the two barriers around a meeting's `phase += 1` | page_table_det, ragged_mixed | clean: the other one fans out thread 0's take |
| both barriers around a meeting's `phase += 1` | page_table_det, ragged_mixed | error: `select` accesses `state` without a declared permission |

These are the controls and verdicts of the accepted report.

## GPU correctness

<!-- gpu -->
`tests/examples/test_radix_topk_multi_cta.py --full` ran on local B200 GPU 5 (CUDA 13.4) on 2026-11-08:
342 passed. Each case runs the port twice on fresh outputs and a zeroed workspace. The criterion is the
original's `compare_outputs`: deterministic configurations match bit for bit, the others by the multiset of
selected values. The cases are every `CONFIGS` and `BENCH_CONFIGS` entry except the 12 below.
<!-- /gpu -->

### Excluded configurations

On 12 float16 and bfloat16 configurations with `vec_size` 1, the pinned original itself faults with a
misaligned address. Each has an odd `chunk_size`, and `frontier.upstream_smem_misaligned` selects exactly these
12. The cause is the pinned tirx-lite shared pool: it places the `uint32` `s_last` right after the odd-length
16-bit `s_ordered` without 4-byte alignment (byte offset 117250 in `f16_basic_r4_l115185_k256_vec1`).

On the same configuration, the old toolchain's original runs correctly, and the old and new instruction streams
are identical. These configurations are excluded from the GPU matrix because the reference itself fails on
them.
