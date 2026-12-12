# FlashInfer RMSNorm validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence was produced by:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_rmsnorm --stages verify --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_rmsnorm --stages checkers faults --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_rmsnorm --stages cost --timeout 1800 --workers 16
```

The retained results are under `.scratch/migration-results/flashinfer_rmsnorm/`. CUDA could not initialize on
the local machine, so GPU correctness remains pending.

## Accepted scope

All accepted matrices use `enable_pdl=False`, matching the old frontier. MK rejects
`programmatic_stream_serialization=True`: it models the in-kernel `griddepcontrol` ordering instructions but not
overlap between dependent launches. Per the user's 2026-11-15 scope decision, the unchanged PDL source is an
explicit unverified model gap rather than a weakened declaration or modified implementation.

## Source and structural verification

The SHA-256 of `original.py` is
`d66e3f9d57cc57fc982e1f5db0b918a04f1388722175f30b1a489dd03b91b42e`, exactly matching the pinned source.
Marker erasure is structurally equal on five single-CTA/strided cases. The four cluster cases (2, 4, 8, and 16
CTAs) have the declared difference from [plan.md](plan.md): the source shared-byte allocation is split at the
mbarrier offset. Byte offsets, storage size, operations, and ordering are preserved. All nine structural cases
passed.

## Checker matrix

MK checks the annotated program. Upstream Racecheck and Synccheck check both the pinned original and the
marker-erased program.

| Frontier | MK (wall) | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| `rms_fp16_tpr8_check` | clean (7.74 s) | clean / clean | clean / clean |
| `gemma_bf16_vec2_check` | clean (4.29 s) | review / review | review / review |
| `rms_fp16_warp_reduce` | clean (7.44 s) | clean / clean | clean / clean |
| `gemma_bf16_sync_vec1` | clean (10.65 s) | review / review | review / review |
| `rms_fp16_cluster1_capacity_check` | clean (10.05 s) | clean / clean | clean / clean |
| `rms_fp16_cluster2_check` | clean (8.27 s) | clean / clean | clean / clean |
| `gemma_bf16_cluster4_check` | clean (9.67 s) | clean / clean | clean / clean |
| `rms_fp16_cluster8_check` | clean (12.40 s) | clean / clean | clean / clean |
| `gemma_bf16_cluster16_check` | clean (16.58 s) | clean / clean | clean / clean |
| `rms_fp16_strided_check` | clean (3.93 s) | review / review | review / review |
| `large_rms_bf16_m32_h4096_xc_yc_pdl0` | clean (4.53 s) | clean / clean | clean / clean |
| `large_rms_bf16_m64_h8192_xc_yc_pdl0` | clean (5.24 s) | clean / clean | clean / clean |
| `large_gemma_bf16_m32_h4096_xc_yc_pdl0` | clean (3.77 s) | clean / clean | clean / clean |
| `large_gemma_bf16_m64_h8192_xc_yc_pdl0` | clean (4.78 s) | clean / clean | clean / clean |

All 14 MK cells are clean. The three non-divisible tail shapes (`H=66`, `H=16385`, and strided `H=500`) make
the old checkers conservatively materialize masked vector-tail register bytes with zero and return `review`.
The same diagnostics and verdicts occur on the unmodified original and the marker-erased port; their expected
upstream verdicts are recorded per frontier. They are not MK exceptions.

No original synchronization defect was found. The migration does not repair or otherwise change the original.

## Soundness controls

| Injected omission | Frontier | MK result |
|---|---|---|
| target-completed give of one remote four-byte partial | `rms_fp16_cluster2_check` | error: the reduce take lacks the live write share |
| reduce task's `sums` mbarrier take | `rms_fp16_cluster2_check` | error: the shared partial read has no permission |

Both transient source patches changed the traced structure, produced the expected `error`, and matched their
declared expectations.

## Checker cost

The cost run started at load 7.59 (all recorded case loads 5.2--8.8), below the required threshold of 30. Each
series has three sizes and runs one case at a time with 16 workers. `Floor` is NumSim on the marker-erased program;
`count` is MK's count-only engine. The source's launch is dynamic in `runtime_M`, whereas the non-analysis floor
compiler requires a static extent. For cost cases only, the frontier binds it to the equivalent
`ceildiv(M, rows)`; every input passes `runtime_M=M`, and the device body remains unchanged.

| Variant | Scaling point | Floor | MK | Count | MK/floor |
|---|---|---:|---:|---:|---:|
| RMS | M=2, H=4096 | 0.041 s | 0.099 s | 0.017 s | 2.40 |
| RMS | M=32, H=4096 | 0.101 s | 0.292 s | 0.115 s | 2.88 |
| RMS | M=98, H=4096 | 0.163 s | 0.773 s | 0.167 s | 4.75 |
| Gemma | M=2, H=4096 | 0.018 s | 0.099 s | 0.017 s | 5.57 |
| Gemma | M=32, H=4096 | 0.101 s | 0.292 s | 0.116 s | 2.89 |
| Gemma | M=98, H=4096 | 0.164 s | 0.800 s | 0.142 s | 4.89 |
| RMS | M=32, H=1024 | 0.097 s | 0.140 s | 0.089 s | 1.45 |
| RMS | M=32, H=4096 | 0.123 s | 0.292 s | 0.115 s | 2.37 |
| RMS | M=32, H=8192 | 0.132 s | 0.519 s | 0.115 s | 3.92 |
| Gemma | M=32, H=1024 | 0.096 s | 0.141 s | 0.090 s | 1.46 |
| Gemma | M=32, H=4096 | 0.123 s | 0.291 s | 0.115 s | 2.38 |
| Gemma | M=32, H=8192 | 0.135 s | 0.521 s | 0.117 s | 3.85 |

Against row count, the MK growth exponent is 0.39 from M=2 to 32 and 0.87--0.90 from M=32 to 98. Against
hidden size it is 0.53 from H=1024 to 4096 and 0.83--0.84 from H=4096 to 8192. The largest aggregate CPU-time
terms at M=98 are `ledger` (5.00--5.06 s) and `intra_give` (1.94--2.00 s); at H=8192 they are again `ledger`
(2.74--2.83 s) and `intra_give` (2.16--2.17 s).

Some individual bookkeeping terms are superlinear even though MK wall time is sublinear: M=2 to 32 gives
`ledger` alpha+beta 1.82--1.90, and H=4096 to 8192 gives `intra_give` 1.76--1.79,
`intra_enter` 1.58, and `fragments`/`intra_sync` 1.42. In the row series, calls grow linearly while the per-call
permission ledger grows more expensive. In the hidden series, the source changes tiling from four rows of 32
threads at H=1024, through two rows of 64, to one row of 128 at H=8192; larger ownership spans and fragment sets
raise the per-call cost. These are checker bookkeeping effects across source dispatch regimes, not superlinear
kernel work.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test covers all 145 non-PDL source configurations
in `CONFIGS`; the four non-PDL benchmark shapes are already included there, so `GPU_BENCH_CASES` has no additional
entries.
<!-- /gpu -->
