# FlashInfer add/RMSNorm/FP4 quantization validation report

Accepted offline on 2026-11-15/16 with target `sm_100a`.  The accepted scope is `enable_pdl=False`; the unchanged
PDL statements remain the explicit model gap in [plan.md](plan.md).  The main evidence files are:

```text
.scratch/migration-results/flashinfer_add_rmsnorm_fp4quant/run-2026-11-16T012820.434650+0000.json
.scratch/migration-results/flashinfer_add_rmsnorm_fp4quant/run-2026-11-16T011830.866663+0000.json
```

They were produced with:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_add_rmsnorm_fp4quant --stages verify checkers faults --timeout 1800 --workers 8 --jobs 10
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_add_rmsnorm_fp4quant --stages cost --timeout 1800 --workers 16
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`364e54427a69e4d341efc886fafb6b9b6f9455b667a823210969bd058c3761d0`, exactly matching the pinned source.
All ten single-CTA marker-erasure cases are structurally equal.  All four cluster cases have the declared
difference: output blocks are partitioned by `block_y`, shared storage is split at the mbarrier, and the repaired
CTA-local residual handoff uses one CTA barrier.  The 14/14 structural matrix covers all thread-per-row regimes
and 2/4/8/16-CTA clusters through `H=524,288`.

The generated IR stays bounded:

| H | Source chars | Port chars | Source full materialization | Port full materialization |
|---:|---:|---:|---:|---:|
| 64 | 48,225 | 65,134 | 0.217 s | 0.238 s |
| 4,096 | 134,569 | 213,265 | 0.665 s | 1.529 s |
| 32,768 | 226,151 | 278,114 | 1.442 s | 1.645 s |
| 524,288 | 228,048 | 283,313 | 1.390 s | 1.661 s |
| 1,048,576 | 411,387 | 458,991 | 3.505 s | 3.779 s |

Increasing `H` by 16 times from 32,768 to 524,288 grows port IR by only 1.9%.  The final point crosses the source
regime where static vector blocks per thread double from 16 to 32; it is a bounded specialization jump, not
input-sized expansion.  Building and printing all five source/port pairs in one process peaked at 994,664 KiB.

The checker run used ten concurrent jobs.  An initial cold run that materialized similar large specializations
together reported 32--88 seconds per MK cell; the final warm run was 3.3--10.4 seconds, and the isolated full
materialization measurements above take at most 3.8 seconds.  The cold wall time is cache/resource contention,
not IR growth.  In an exploratory
matrix with every cluster size, the old source's cluster8 Racecheck took about 106 seconds and cluster16 grew
beyond four minutes and about 17 GiB before termination; that is enumeration of its overlapping write pairs.
Cluster4/8/16 therefore remain in structural verification, while the formal checker matrix uses cluster2 as the
race witness.

## Checker matrix

The accepted run completed 21 frontiers with five checkers each, 105/105 cells with no timeout.  Every MK cell
is clean.  The ten benchmark frontiers cover NV/MX scale formats, large rows, global and swizzled scales, both
scale layouts, optional normalized output, and a 3-D input wrapper.

| Frontier group | MK | Original Race/Sync | Erased port Race/Sync |
|---|---|---|---|
| four subwarp/column-tail cases | clean | review / review | review / review |
| tpr32 H3072 and tpr64 H3088 | clean | review / review | review / review |
| block32 E4M3 global-scale H4096 | clean | review / review | review / review |
| warp reduction and tpr128/tpr256 | clean | clean / clean | clean / clean |
| cluster2 H32768 | clean | **error** / clean | clean / clean |
| ten benchmark cases | clean | clean / clean | clean / clean |

The seven `review` cases are identical on the pinned original and erased port.  They exercise masked `cp.async`
tail bytes that the old checker zero-materializes and are recorded upstream limitations, not MK exceptions.

## Original defect and repair

For `cluster_n > 1`, the pinned source launches `block_y` but computes each output `sf_index` without it.  Every
CTA consequently writes the same packed values and scale bytes.  Racecheck reports the resulting global
write/write race on cluster2, while Synccheck is clean.

The port starts each CTA at `block_y * (cols / block_size)` and iterates over only its local blocks.  Input work
was already partitioned on the same column boundaries.  Residual consumers are therefore CTA-local after the
repair, so the later source cluster rendezvous narrows to one source-equivalent CTA `bar.sync`.  The earlier
cluster rendezvous used to complete the reduction remains unchanged.  The marker-erased repair is clean, and
restoring the original output loop makes MK reject the overlapping writes.

## Permission model and soundness controls

`statistics` owns exact per-thread input and staging fragments.  The `sums` cluster mbarrier carries each
target-completed four-byte partial to `reduce`.  `publish_residual` and its barrier handoff reshape exact
eight-value producer fragments into the 16/32-value blocks owned by each `quantize` task.  Large fragment sets
use `mk.permission.each`; invalid runtime rows produce empty slices.  Dead single-CTA reduction scratch remains
owned until task/launch end because the source never reuses it; this avoids inventing a cross-lane release event.

| Injected fault | Frontier | MK result |
|---|---|---|
| remove a quantize launch take | FP16 subwarp H64 | error |
| remove a target-completed partial give | cluster2 H32768 | error |
| remove the reduce task's `sums` take | cluster2 H32768 | error |
| restore the original unpartitioned output loop | cluster2 H32768 | error |

All four mutations changed the traced structure, matched their diagnostic pattern, and produced the declared
error verdict.

## Checker cost model

All 12 cost cases ran alone with 16 workers and were clean; recorded load was 10.1--28.4, below the threshold of
30.  `Floor` is NumSim on marker-erased code and `count` is MK's count-only engine.  Only cost cases bind the
dynamic row grid to the equal static `ceildiv(M, rows)` required by the floor; inputs still pass `runtime_M=M`.

| Variant | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| NV | M=1, H=4096 | 0.047 s | 0.155 s | 0.028 s | 3.31 |
| NV | M=32, H=4096 | 0.153 s | 0.414 s | 0.163 s | 2.71 |
| NV | M=128, H=4096 | 0.423 s | 1.468 s | 0.518 s | 3.47 |
| MX | M=1, H=4096 | 0.034 s | 0.146 s | 0.027 s | 4.28 |
| MX | M=32, H=4096 | 0.159 s | 0.443 s | 0.165 s | 2.78 |
| MX | M=128, H=4096 | 0.459 s | 1.507 s | 0.656 s | 3.28 |
| NV | M=32, H=1024 | 0.107 s | 0.195 s | 0.097 s | 1.82 |
| NV | M=32, H=4096 | 0.267 s | 0.414 s | 0.163 s | 1.55 |
| NV | M=32, H=8192 | 0.207 s | 0.815 s | 0.283 s | 3.94 |
| MX | M=32, H=1024 | 0.108 s | 0.186 s | 0.097 s | 1.72 |
| MX | M=32, H=4096 | 0.204 s | 0.441 s | 0.165 s | 2.16 |
| MX | M=32, H=8192 | 0.273 s | 0.795 s | 0.294 s | 2.91 |

Total MK wall-time exponents are 0.28--0.32 from M=1 to 32, 0.88--0.91 from M=32 to 128, 0.54--0.62 from
H=1024 to 4096, and 0.85--0.98 from H=4096 to 8192.  Total checking is therefore at most approximately linear
on every measured interval; there is no total superlinear term or compile-size expansion.

There are local superlinear attribution terms.  On the hidden axis, `intra_give` is persistent: aggregate
exponents are 1.31 from H=1024 to 4096 and 1.61/1.65 from 4096 to 8192 for NV/MX.  A give searches ownership
history classes covering larger regions, the same known RMSNorm checker behavior.  At H=8192 it accounts for
2.98 s NV and 2.88 s MX of aggregate CPU time.  `ledger` reaches 1.49 NV and 1.95 MX only across the first tiling
transition, then becomes sublinear; it is a dispatch/tiling-regime spike rather than a sustained power law.

On the row axis, early `ledger` exponents are 1.25 NV and 1.41 MX, falling to 1.03 or below from M=32 to 128.
At M=128, `ledger` is the largest aggregate CPU term (4.86/4.76 s), followed by `intra_give` (3.85/3.93 s) and
`intra_access` (1.73/1.91 s).  These are reasonable current checker-bookkeeping costs and optimization targets,
not superlinear GPU-kernel work.

The model is reliable for event counts and attribution: its terms explain the measured regime changes and the
total wall curve stays consistent with those counts.  It is not independently validated as a predictive model,
because each series has only three points and no held-out fourth size; local exponents should not be extrapolated
far beyond the measured range.

## GPU correctness

Not run: PyTorch reports CUDA unavailable and zero devices.  The pending GPU matrix contains all 1,243 non-PDL
source configurations plus ten non-PDL benchmark cases.
