# FlashInfer LayerNorm validation report

Accepted offline on 2026-11-15 with the toolchain pinned in `toolchain.toml` and target `sm_100a`. Evidence under
`.scratch/migration-results/flashinfer_layernorm/` was produced by:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_layernorm --stages verify --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_layernorm --stages checkers faults --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_layernorm --stages cost --timeout 1800 --workers 16
```

## Accepted scope and verify

Accepted matrices use `enable_pdl=False`, matching the old frontier. The unchanged PDL path remains the explicit
model gap described in [plan.md](plan.md). CUDA could not initialize, so all acceptance ran offline.

`original.py` has the pinned SHA-256
`435327e9a2cbcfbfa9c061b69ccce8079292fa4a308d339226bd4dfaaf652a09`. Marker erasure is structurally equal to
the pinned original on all seven cases: one-warp and multi-warp reductions, vec1/vec2/vec8 tails, two vector
blocks, H=16384, and the strided ABI.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check the pinned original and marker-erased program.

| Frontier | MK (wall) | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| `one_warp_vec8_tail_check` | clean (6.17 s) | clean / clean | clean / clean |
| `one_warp_full_check` | clean (4.06 s) | clean / clean | clean / clean |
| `vec2_tail_check` | clean (9.27 s) | clean / clean | clean / clean |
| `vec1_tail_check` | clean (5.96 s) | clean / clean | clean / clean |
| `multiwarp_full_check` | clean (5.98 s) | clean / clean | clean / clean |
| `vec1_two_blocks_check` | clean (10.63 s) | clean / clean | clean / clean |
| `max_hidden_check` | clean (21.22 s) | clean / clean | clean / clean |
| `strided_tail_check` | clean (5.81 s) | clean / clean | clean / clean |
| benchmark M=128, H=128 | clean (5.45 s) | clean / clean | clean / clean |
| benchmark M=128, H=16384 | clean (27.78 s) | clean / clean | clean / clean |

All 50 checker cells are clean. No original synchronization defect was found, and the migration contains no
repair.

## Soundness controls

| Injected omission | Frontier | MK result |
|---|---|---|
| statistics input take | `multiwarp_full_check` | error: the input read has no permission |
| affine gamma/beta/output take | `strided_tail_check` | error: the gamma read has no permission |
| statistics closing CTA barrier | `multiwarp_full_check` | error: shared-scratch reads are not ordered before the collective give |

All three transient patches changed the traced structure and matched their expected `error` verdicts.

## Checker cost

The run started at load 24.96; recorded case loads were 12.2--23.5, below the required threshold of 30. The
dynamic source grid is bound to the equivalent constant M for the non-analysis floor only, as described in the
plan. Every case ran alone with 16 workers and was clean.

| Series | Shape | Floor | MK | Count-only | MK/floor |
|---|---|---:|---:|---:|---:|
| rows | M=1, H=1024 | 0.014 s | 0.013 s | 0.005 s | 0.93 |
| rows | M=3, H=1024 | 0.095 s | 0.090 s | 0.089 s | 0.95 |
| rows | M=128, H=1024 | 0.202 s | 0.408 s | 0.168 s | 2.02 |
| hidden | M=3, H=128 | 0.094 s | 0.089 s | 0.089 s | 0.95 |
| hidden | M=3, H=1024 | 0.099 s | 0.089 s | 0.090 s | 0.90 |
| hidden | M=3, H=16384 | 0.131 s | 0.417 s | 0.122 s | 3.20 |

From M=3 to 128, MK grows with exponent 0.40 versus floor 0.20 and count-only 0.17. The largest aggregate term
at M=128 is `ledger` (2.51 CPU s), followed by `intra_access` (0.31 s), `intra_give` (0.22 s), and `launcher`
(0.22 s). Calls grow linearly, while positive per-call beta makes these terms exceed the count-only exponent;
`ledger` is superlinear at alpha+beta 1.72 (beta 0.72), reflecting a larger permission ledger per row. The M=1
to 3 exponents are dominated by the very small M=1 timing; `intra_give` still has positive beta 0.26.

From H=1024 to 16384, MK grows with exponent 0.56 versus floor 0.10 and count-only 0.11. At H=16384,
`intra_give` is the largest aggregate term (0.58 CPU s), then `intra_access` (0.10 s) and `ledger` (0.06 s).
`intra_give` has alpha 0.75 and beta 1.05, hence alpha+beta 1.80: the source moves from four warps with one vector
block to 32 warps with two blocks, so each collective scratch give covers a much larger ownership set. Other
reported terms are near-linear (`dispatch` 1.04, `pieces` 1.01, `intra_access` 1.03, `intra_take` 1.00), while
their positive beta explains why they exceed the low count-only exponent.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize. The test covers all 22 non-PDL configurations from the pinned source; its
benchmark configurations are already included, so there are no additional GPU benchmark cases.
<!-- /gpu -->
