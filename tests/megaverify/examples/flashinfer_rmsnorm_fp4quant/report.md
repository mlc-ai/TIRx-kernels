# FlashInfer RMSNorm/FP4 quantization validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence under `.scratch/migration-results/flashinfer_rmsnorm_fp4quant/` was produced by:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_rmsnorm_fp4quant --stages verify checkers faults --timeout 1800 --workers 8 --jobs 12
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_rmsnorm_fp4quant --stages cost --timeout 1800 --workers 16
```

The accepted scope uses `enable_pdl=False`. The unchanged PDL path remains the explicit model gap described in
[plan.md](plan.md). CUDA could not initialize locally, so GPU correctness remains pending.

## Source and structural verification

`original.py` has SHA-256
`dff7d1389a163959fa8c3cc41ccba8a49427513ef444192b53414158be47ba98`, exactly matching the pinned source.
Marker erasure is structurally equal on all ten single-CTA cases. The four cluster cases have the two declared
differences from the plan: the source shared allocation is split at its mbarrier offset, and output scale blocks
are partitioned by `block_y` to repair the original's overlapping cluster stores. All 14 structural cases passed,
including 2-, 4-, 8-, and 16-CTA clusters through `H=1,048,576`.

The generated IR remains bounded: representative `H=64`, `H=4096`, and repaired `H=131072` specializations
were about 32, 132, and 246 KiB when printed. Large vector-block permission sets use `mk.permission.each`, and
the scale loop stays rolled for the large regimes; no input-sized host expansion is present.

## Checker matrix

MK checks `program.py`; upstream Racecheck and Synccheck check both the pinned original and marker-erased port.

| Frontier | MK (wall) | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| FP16 subwarp, M17 H64 | clean (3.24 s) | review / review | review / review |
| MX BF16 subwarp, M17 H64 | clean (11.05 s) | review / review | review / review |
| BF16 swizzled column tail, M129 H80 | clean (7.19 s) | review / review | review / review |
| MX FP16 column tail, H160 | clean (11.37 s) | review / review | review / review |
| FP16 warp reduction, M4 H4096 | clean (3.93 s) | clean / clean | clean / clean |
| BF16 tpr32, H3072 | clean (6.42 s) | review / review | review / review |
| BF16 tpr64, H3088 | clean (28.63 s) | review / review | review / review |
| BF16 tpr128, H6160 | clean (26.92 s) | clean / clean | clean / clean |
| BF16 tpr256, H16400 | clean (38.07 s) | clean / clean | clean / clean |
| block32 E4M3 global scale, H4096 | clean (3.77 s) | review / review | review / review |
| BF16 cluster2, H131072 | clean (18.99 s) | **error** / clean | clean / clean |
| BF16 cluster4, H262144 | clean (20.21 s) | **error** / clean | clean / clean |
| BF16 cluster8, H524288 | clean (25.35 s) | **error** / clean | clean / clean |
| BF16 cluster16, H1048576 | clean (34.16 s) | **error** / clean | clean / clean |
| benchmark NV, M32 H4096 | clean (3.84 s) | clean / clean | clean / clean |
| benchmark NV large, M64 H8192 | clean (4.75 s) | clean / clean | clean / clean |
| benchmark NV global, M32 H4096 | clean (3.88 s) | clean / clean | clean / clean |
| benchmark NV swizzled, M32 H4096 | clean (3.79 s) | clean / clean | clean / clean |
| benchmark MX, M32 H4096 | clean (3.77 s) | clean / clean | clean / clean |
| benchmark 3D NV, M1024 H128 | clean (3.55 s) | clean / clean | clean / clean |

All 20 MK cells are clean. The seven `review` cases execute source rows or vector tails whose shared bytes are
zero-materialized by the old checkers after a masked `cp.async`; the diagnostics and verdicts are identical on
the unmodified original and erased port. They are recorded upstream limitations, not MK exceptions.

## Defect of the original

For `cluster_n > 1`, the pinned source launches `block_y` but computes every output `sf_index` without it, so
every CTA writes all packed output and scale blocks. Racecheck reports unordered global write/write pairs between
cluster CTAs on all four cluster frontiers; Synccheck is clean. The same indexing appears in upstream FlashInfer
commit `f2e04400` linked from the plan.

The repaired port changes only the output work partition: each CTA starts at
`block_y * (cols / block_size)` and iterates over its local `cols / block_size` blocks. Its input staging was
already partitioned at exactly those CTA column boundaries. The marker-erased repaired port is Racecheck- and
Synccheck-clean on cluster sizes 2, 4, 8, and 16. Restoring the original loop is also a soundness control and
causes MK to reject the overlapping writes. Per user instruction, no `verifier-bug-cases` branch was written.

## Permission metadata and task identities

Statistics permissions name each source thread's exact input and shared staging fragments. Quantization names one
16- or 32-value input/weight block, packed output bytes, and one scale byte. Invalid tail iterations receive empty
slices. Their task identity includes row, CTA, loop iteration, and lane; this prevents an invalid tail such as
row 12/block 4 from sharing an item number with row 13/block 0. This is metadata only and erases completely.

The optional CTA-shared global-scale read retains the source port's `block_x` launcher identity. Giving it back
under a per-thread identity is rejected by MK on the multi-row subwarp frontier because that loan does not close;
the accepted declaration has a matching take/give identity.

## Soundness controls

| Injected fault | Frontier | MK result |
|---|---|---|
| remove the quantize task's launch take | FP16 subwarp H64 | error |
| remove the target-completed give of a remote four-byte partial | cluster2 H131072 | error |
| remove the reduce task's `sums` mbarrier take | cluster2 H131072 | error |
| restore the original unpartitioned cluster output loop | cluster2 H131072 | error |

All four transient patches changed the traced structure and matched their declared error verdicts.

## Checker cost

The cost run started at load 6.81; recorded case loads were 5.8--9.0, below the required threshold of 30. Every
case ran alone with 16 workers and was clean. `Floor` is NumSim on the erased program and `count` is MK's
count-only engine. For cost only, the dynamic row grid is bound to the equal static `ceildiv(M, rows)` required by
the floor; every input passes `runtime_M=M`.

| Variant | Scaling point | Floor | MK | Count | MK/floor |
|---|---|---:|---:|---:|---:|
| NV | M=1, H=4096 | 0.025 s | 0.061 s | 0.013 s | 2.49 |
| NV | M=32, H=4096 | 0.115 s | 0.299 s | 0.131 s | 2.59 |
| NV | M=128, H=4096 | 0.300 s | 1.080 s | 0.320 s | 3.60 |
| MX | M=1, H=4096 | 0.023 s | 0.054 s | 0.012 s | 2.32 |
| MX | M=32, H=4096 | 0.113 s | 0.240 s | 0.128 s | 2.13 |
| MX | M=128, H=4096 | 0.280 s | 1.011 s | 0.291 s | 3.61 |
| NV | M=32, H=1024 | 0.100 s | 0.116 s | 0.090 s | 1.16 |
| NV | M=32, H=4096 | 0.146 s | 0.244 s | 0.129 s | 1.66 |
| NV | M=32, H=8192 | 0.163 s | 0.435 s | 0.176 s | 2.67 |
| MX | M=32, H=1024 | 0.103 s | 0.115 s | 0.091 s | 1.12 |
| MX | M=32, H=4096 | 0.147 s | 0.222 s | 0.128 s | 1.51 |
| MX | M=32, H=8192 | 0.166 s | 0.392 s | 0.174 s | 2.37 |

MK wall-time exponents are 0.43--0.46 from M=1 to 32 and 0.93--1.04 from M=32 to 128. Along hidden size they
are 0.47--0.54 from H=1024 to 4096 and 0.82--0.84 from H=4096 to 8192. Thus total checking is at most
approximately linear on the measured axes, with no compile-size expansion.

Two principal bookkeeping terms are superlinear. On the row axis, `ledger` has alpha/beta 0.94/0.76 then
1.00/0.22 for NV, and 0.92/0.71 then 1.00/0.54 for MX. It maintains permission/share state for linearly more
task fragments, so its per-call lookup cost also grows; at M=128 it is the largest aggregate term at 7.69 s NV
and 7.27 s MX. This is real checker overhead, not kernel work. Other row terms are essentially linear; isolated
small `sync`, `enter`, `pieces`, and `take` betas are tens of milliseconds in aggregate and near timer
resolution.

On the hidden axis, `intra_give` is persistently superlinear: alpha+beta is 1.30/1.35 from H=1024 to 4096 and
1.68/1.62 from H=4096 to 8192 for NV/MX. Its beta is 0.50--0.68. A give traverses the history classes covering a
larger ownership region, the known RMSNorm behavior documented in the cost model (docs/development/porting.md §3.6); at H=8192 it accounts
for 1.03 s NV and 1.00 s MX of aggregate CPU time. `ledger` spikes superlinearly only across the first tiling
transition and becomes sublinear across the second, so it is not a sustained hidden-size power law.

These terms are reasonable consequences of the current checker data structures, but neither is intrinsic to the
GPU kernel and both are optimization opportunities. The model is reliable here for counters and attribution;
with only three points per series and no held-out fourth size, this run does not independently validate predictive
error or justify extrapolating the local exponents.

## GPU correctness

<!-- gpu -->
Not run: PyTorch reports CUDA unavailable and zero devices. The GPU test covers all 1,023 non-PDL source
configurations; the six non-PDL benchmark labels are additional cases.
<!-- /gpu -->
