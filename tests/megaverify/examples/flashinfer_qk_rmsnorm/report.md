# FlashInfer QK RMSNorm validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence under `.scratch/migration-results/flashinfer_qk_rmsnorm/` was produced by:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_qk_rmsnorm --stages verify --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_qk_rmsnorm --stages checkers faults --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_qk_rmsnorm --stages cost --timeout 1800 --workers 16
```

## Accepted scope and source verification

All accepted matrices use `enable_pdl=False`, matching the old checker frontier. The unchanged PDL path remains
the explicit model gap described in [plan.md](plan.md). CUDA could not initialize, so GPU correctness remains
pending.

`original.py` has the pinned SHA-256
`b9941413d375aaf1a0f9afe17dab473129352ca9bd591e6848eb4af9794dc174`. Marker erasure is structurally equal to
the pinned original on all 12 cases: scalar, vec1/2/4/8 and tail paths, synchronous/asynchronous staging,
one-/multi-warp reduction, one/two/28/29/65 vector blocks, H through 57352, and the strided ABI.

## Checker matrix

MK checks `program.py`; upstream Racecheck and Synccheck check the pinned original and marker-erased program.

| Frontier | MK (wall) | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| `h1_scalar_check` | clean (3.02 s) | review / review | review / review |
| `h64_async_vec8_check` | clean (3.10 s) | review / review | review / review |
| `h66_vec2_tail_check` | clean (3.08 s) | review / review | review / review |
| `h68_vec4_tail_check` | clean (3.16 s) | review / review | review / review |
| `h111_sync_vec1_check` | clean (3.15 s) | review / review | review / review |
| `h128_async_full_check` | clean (3.14 s) | review / review | review / review |
| `h512_two_blocks_check` | clean (3.30 s) | review / review | review / review |
| `h4096_multiwarp_check` | clean (3.59 s) | clean / clean | clean / clean |
| `h16385_sync_multiwarp_check` | clean (6.70 s) | review / review | review / review |
| `h57344_async_large_check` | clean (10.15 s) | clean / clean | clean / clean |
| `h57352_sync_large_check` | clean (9.26 s) | review / review | review / review |
| `strided_abi_check` | clean (3.20 s) | review / review | review / review |
| benchmark RMS BF16 B32 N32 H128 | clean (3.78 s) | clean / clean | clean / clean |
| benchmark RMS FP16 B16 N64 H128 | clean (3.61 s) | clean / clean | clean / clean |
| benchmark Gemma BF16 B32 N32 H128 | clean (3.58 s) | clean / clean | clean / clean |

All 15 MK cells are clean. The old checkers return `review` where masked invalid rows, vector tails, or packed
don't-care lanes cause register/shared bytes to be materialized with zero. Every such verdict and diagnostic is
the same on the pinned original and marker-erased port; the expected upstream verdicts are recorded per frontier.
They are not MK exceptions.

No original synchronization defect was found. The migration does not repair or otherwise change the original.

## Permission-metadata compile size

The first draft enumerated every vector block separately in four permission tuples. This preserved marker
erasure but repeated complex address expressions in every take and give, causing nonlinear Rust compilation.
The accepted port keeps tuples for at most eight blocks and uses `mk.permission.each` for 28--65 blocks. The
symbolic form names the same exact per-thread fragments and disappears entirely under marker erasure.

| Shape | Generated Rust before / after | Cold MK wall before / after |
|---|---:|---:|
| H=16385, 65 blocks | 4.69 / 2.14 MB | 912.9 / 14.0 s |
| H=57344, 28 blocks | 6.71 / 5.47 MB | 376.2 / 31.9 s |
| H=57352, 29 blocks | 6.36 / 5.21 MB | 156.0 / 21.2 s |

The accepted checker matrix above was rerun after this change; the three large MK cells took 6.70, 10.15, and
9.26 seconds in that parallel acceptance run.

## Soundness controls

| Injected omission | Frontier | MK result |
|---|---|---|
| statistics input/weight/staging take | `h4096_multiwarp_check` | error: asynchronous shared write has no permission |
| normalize staged-input take | `h128_async_full_check` | error: staged shared read has no permission |
| normalize output take | `strided_abi_check` | error: global output write has no permission |
| normalize output take, 65-block symbolic fragments | `h16385_sync_multiwarp_check` | error: global output write has no permission |
| statistics closing CTA barrier | `h4096_multiwarp_check` | error: collective give does not follow a peer shared read |

All five transient fault cells changed the traced structure and matched their declared `error` verdicts.

## Checker cost

The cost run began at load 25.0; recorded loads were 9.6--25.0, below the required threshold of 30. Each case
ran alone with 16 workers and was clean. `Floor` is NumSim on the marker-erased program and `count` is MK's
count-only engine. The source's dynamic grid is bound to the equivalent static extent only for the floor, as
described in the plan; runtime B and N retain the same values.

| Series | Shape | Floor | MK | Count-only | MK/floor |
|---|---|---:|---:|---:|---:|
| rows | B=1, N=4, H=128 | 0.013 s | 0.011 s | 0.003 s | 0.85 |
| rows | B=99, N=4, H=128 | 0.125 s | 0.225 s | 0.123 s | 1.80 |
| rows | B=989, N=4, H=128 | 0.617 s | 4.383 s | 0.474 s | 7.11 |
| hidden | B=19, N=7, H=64 | 0.097 s | 0.092 s | 0.091 s | 0.95 |
| hidden | B=19, N=7, H=256 | 0.098 s | 0.168 s | 0.091 s | 1.71 |
| hidden | B=19, N=7, H=512 | 0.102 s | 0.219 s | 0.118 s | 2.16 |

For rows 396 to 3956, the floor, MK, and count-only exponents are 0.69, 1.29, and 0.59. At the largest point,
`ledger` is the dominant aggregate term (58.46 s), followed by `launcher` (1.62 s), `intra_give` (0.96 s),
`intra_access`/`pieces` (0.77/0.76 s), and `intra_take` (0.46 s). Ledger calls are linear but cost per call grows
with beta 0.66, giving alpha+beta 1.65. `fragments` and `intra_sync` are also mildly superlinear at 1.18 and
1.16 (beta 0.18 and 0.16); the other reported terms grow about linearly, above the sublinear count-only wall
exponent. This is launch-ledger bookkeeping and parallel shard contention, not superlinear QK RMSNorm work.
The B=1 to 99 exponents are dominated by the tiny first timing.

For hidden 64 to 256, the source changes from 16 rows of eight threads to four rows of 32 threads. Count-only is
flat while the event counts and principal terms grow about linearly with the roughly fourfold instance count;
`ledger` is the outlier at alpha+beta 1.81 (beta 0.85). From H=256 to 512, the source keeps the same threads and
rows but changes from one to two vector blocks. MK grows with exponent 0.38, nearly count-only's 0.37.
`intra_give` calls stay fixed while their aggregate time rises from 0.052 to 0.190 s, giving beta 1.87; each give
now resolves twice the fragment/history set. Other positive-beta terms are `dispatch` 0.55, `pieces` 0.53, and
`intra_take` 0.22, while their total exponents remain below 0.85 except `intra_access` at 0.91. At H=512 the
largest terms are `ledger` (0.99 s), `intra_give` (0.19 s), `intra_access` (0.11 s), and `launcher` (0.11 s).
These are local single-run exponents across source dispatch regimes; the counters and bottleneck direction are
more reliable than extrapolating the exact powers.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize. The GPU test covers all 200 non-PDL source configurations; the three non-PDL
benchmark configurations are already included, so `GPU_BENCH_CASES` adds none.
<!-- /gpu -->
