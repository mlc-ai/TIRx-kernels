# FlashInfer fused-add RMSNorm validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence under `.scratch/migration-results/flashinfer_fused_add_rmsnorm/` was produced by:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_fused_add_rmsnorm --stages verify --timeout 1800 --workers 4 --jobs 4
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_fused_add_rmsnorm --stages checkers faults --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_fused_add_rmsnorm --stages cost --timeout 1800 --workers 16
```

## Accepted scope and source verification

All accepted matrices use `enable_pdl=False`, matching the old checker frontier. The unchanged PDL path remains
the explicit model gap described in [plan.md](plan.md). CUDA could not initialize, so GPU correctness remains
pending.

`original.py` has the pinned SHA-256
`caac42fe162d1b922df379c9a70d8cffce40292c4d1636f389cadbffef606260`. Marker erasure is structurally equal on
the five single-CTA/strided cases. The five cluster cases (2, 4, 8, and two 16-CTA regimes) have the declared difference from
the plan: the source shared-byte allocation is split at the mbarrier offset. Byte offsets, total storage,
operations, and ordering are preserved. All 10 structural cases passed, including the rolled-loop
`H=1,048,576` fallback.

## Checker matrix

MK checks `program.py`; upstream Racecheck and Synccheck check both the pinned original and marker-erased program.

| Frontier | MK (wall) | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| `fused_fp16_tpr8_check` | clean (6.27 s) | clean / clean | clean / clean |
| `gemma_bf16_vec2_check` | clean (6.38 s) | review / review | review / review |
| `fused_fp16_warp_reduce` | clean (57.67 s) | clean / clean | clean / clean |
| `gemma_bf16_sync_vec1` | clean (10.80 s) | review / review | review / review |
| `fused_fp16_cluster2_check` | clean (11.50 s) | clean / clean | clean / clean |
| `gemma_bf16_cluster4_check` | clean (12.28 s) | clean / clean | clean / clean |
| `fused_fp16_cluster8_check` | clean (14.10 s) | clean / clean | clean / clean |
| `gemma_bf16_cluster16_check` | clean (16.19 s) | clean / clean | clean / clean |
| `fused_fp16_cluster16_sync_check` | clean (26.27 s) | clean / clean | clean / clean |
| `gemma_bf16_cluster1_sync_fallback_check` | clean (49.29 s) | clean / clean | clean / clean |
| `fused_fp16_strided_check` | clean (32.18 s) | review / review | review / review |
| benchmark fused BF16 M32 H4096 | clean (51.94 s) | clean / clean | clean / clean |
| benchmark fused BF16 M64 H8192 | clean (56.62 s) | clean / clean | clean / clean |
| benchmark Gemma BF16 M32 H4096 | clean (56.75 s) | clean / clean | clean / clean |
| benchmark Gemma BF16 M64 H8192 | clean (54.81 s) | clean / clean | clean / clean |

All 15 MK cells are clean. The three non-divisible tail/strided shapes make the old checkers conservatively
materialize masked register bytes with zero and return `review`. The diagnostics and verdicts are identical on
the unmodified original and marker-erased port; they are recorded expectations, not MK exceptions.

No original synchronization defect was found. The migration does not repair or otherwise change the original.

## Permission metadata and large inputs

The accepted program describes each source thread's input, residual, weight, and two staging fragments exactly.
At large vector-block counts it uses `mk.permission.each` rather than duplicating the address expression in a
Python tuple. The marker-erased program remains unchanged. Structural verification over all 10 cases completed in
3.6 seconds, and the largest checker cells completed in 49--57 seconds. The `H=1,048,576` case spent 41.5 seconds
in native checker execution; this is analysis of the real rolled-loop event stream, not host compilation of an
expanded permission tree.

## Soundness controls

| Injected omission | Frontier | MK result |
|---|---|---|
| target-completed give of one remote four-byte partial | `fused_fp16_cluster2_check` | error: the reduce take lacks the live write share |
| reduce task's `sums` mbarrier take | `fused_fp16_cluster2_check` | error: the shared partial read has no permission |

Both transient source patches changed the traced structure, produced the expected `error`, and matched their
declared expectations.

## Checker cost

The cost run started below load 12; recorded case loads were 4.8--9.4, below the required threshold of 30. Each
case ran alone with 16 workers and was clean. `Floor` is NumSim on the marker-erased program and `count` is MK's
count-only engine. The source's dynamic row grid is bound to the equivalent static `ceildiv(M, rows)` only for the
cost floor; every cost input passes `runtime_M=M`, and checker/GPU kernels remain unchanged.

| Variant | Scaling point | Floor | MK | Count | MK/floor |
|---|---|---:|---:|---:|---:|
| fused | M=2, H=4096 | 0.023 s | 0.129 s | 0.026 s | 5.59 |
| fused | M=32, H=4096 | 0.131 s | 0.350 s | 0.117 s | 2.68 |
| fused | M=98, H=4096 | 0.176 s | 0.968 s | 0.207 s | 5.51 |
| Gemma | M=2, H=4096 | 0.022 s | 0.127 s | 0.026 s | 5.82 |
| Gemma | M=32, H=4096 | 0.131 s | 0.370 s | 0.121 s | 2.82 |
| Gemma | M=98, H=4096 | 0.178 s | 0.921 s | 0.208 s | 5.18 |
| fused | M=32, H=1024 | 0.098 s | 0.144 s | 0.091 s | 1.48 |
| fused | M=32, H=4096 | 0.134 s | 0.344 s | 0.117 s | 2.58 |
| fused | M=32, H=8192 | 0.140 s | 0.575 s | 0.151 s | 4.09 |
| Gemma | M=32, H=1024 | 0.099 s | 0.142 s | 0.092 s | 1.44 |
| Gemma | M=32, H=4096 | 0.110 s | 0.370 s | 0.117 s | 3.37 |
| Gemma | M=32, H=8192 | 0.141 s | 0.587 s | 0.143 s | 4.16 |

Against row count, MK's exponent is 0.36--0.39 from M=2 to 32 and 0.81--0.91 from M=32 to 98. Against hidden
size it is 0.63--0.69 from H=1024 to 4096 and 0.67--0.74 from H=4096 to 8192. At M=98 the largest aggregate
CPU-time terms are `ledger` (5.06--5.90 s), `intra_give` (2.44--2.47 s), and `intra_access` (0.68 s). At H=8192
they are `intra_give` (2.68--2.69 s), `ledger` (2.18--2.33 s), and `intra_access` (0.47 s).

Calls in the row series grow linearly with M, so most terms have alpha near 1 and exceed the count-only wall's
sublinear 0.48--0.55 exponent without being superlinear in work. The M=2 to 32 pair shows a `ledger` beta of
0.87--0.90 and dispatch/launcher betas of 0.24--0.32; from M=32 to 98 ledger beta is -0.02/-0.22 and the main
terms' betas are near zero. The first jump is therefore a small-launch/concurrency-regime effect, not a persistent
power law. The tiny `intra_enter` term has beta 0.44 in the second pair; launcher, dispatch, and fragments show
isolated 0.12--0.25 betas, also without matching growth in the other variant/pair.

Hidden-size scaling changes the source tiling from four rows of 32 threads at H=1024, through two rows of 64, to
one row of 128 at H=8192. Principal event counts grow about linearly. `intra_give` is the persistent superlinear
term: alpha+beta is 1.38 from 1024 to 4096 and 1.79--1.80 from 4096 to 8192, with beta 0.79--0.88. A give resolves
the history classes covering a larger ownership region, the known RMSNorm checker behavior documented in
the cost model (docs/development/porting.md §3.6). `ledger` reaches alpha+beta 1.94--2.12 in the first interval, then its per-call cost falls
at H=8192 (beta -0.65/-1.09), so it is a dispatch-regime spike rather than sustained superlinear complexity.
Pieces, launcher, take, sync, dispatch, and task-enter have local positive betas between 0.1 and 0.58 at one
transition; their aggregate sizes are smaller and the signs are not stable across both transitions. These terms
explain the measured points, but two adjacent dispatch transitions are descriptive rather than a validated
long-range extrapolation. The cost model is accurate for attribution and counters here; no independent fourth
size was used to test predictive error.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize. The GPU test covers all 146 non-PDL source configurations; the four non-PDL
benchmark configurations are already included, so `GPU_BENCH_CASES` adds none.
<!-- /gpu -->
