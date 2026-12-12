# FlashInfer fused-add RMSNorm FP8 quantization validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence is under `.scratch/migration-results/flashinfer_fused_add_rmsnorm_quant/`. The accepted
scope is `enable_pdl=False`; the source-faithful PDL branch remains in `program.py` as the explicit model gap
described in [plan.md](plan.md). CUDA could not initialize locally, so GPU correctness remains pending.

## Source and structural verification

`original.py` has SHA-256
`b6cd347810fd19e0d481d38b1d43c54917863d5a9dd929987cdacaa1a000683e`, exactly matching the pinned source.
Its helper `_tirx_lite_helpers.py` is also a byte-for-byte snapshot with SHA-256
`f27e7924085a58b3503f52ebcc6aa2ca1a949716fe07af329b8195c23114bd15`.

All 12 structural cases passed. Marker erasure is exactly equal for the seven single-CTA, tail, rolled-loop,
and strided cases. The five cluster cases have only the approved difference: the source shared-byte allocation
is split at the mbarrier offset so the `Mbarrier` contract can name the allocation. Byte offsets, total shared
storage, operations, and ordering are unchanged.

The frontier includes `H=64`, non-divisible `H=66`, clusters 2/4/8/16, `H=1,048,576`, the 512-to-513 fragment
rolling boundary, both FP8 formats, and fully strided input/residual/output. Generated IR remains bounded at
roughly 32--98 KiB from `H=64` through `H=1,048,576`; the large permission sets use `mk.permission.each`, so
neither fragment loops nor ownership expressions expand in proportion to H.

## Checker matrix

MK checks `program.py`; upstream Racecheck and Synccheck check both the pinned original and marker-erased port.

| Frontier | MK wall | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| FP16 E4M3, H64, 8 threads/row | clean (3.24 s) | clean / clean | clean / clean |
| BF16 E4M3, H66 tail | clean (5.66 s) | review / review | review / review |
| FP16 E4M3, M4 H4096 | clean (3.49 s) | clean / clean | clean / clean |
| FP16 E4M3, H16385 tail | clean (6.15 s) | review / review | review / review |
| FP16 E4M3, cluster 2 | clean (4.75 s) | clean / clean | clean / clean |
| BF16 E4M3, cluster 4 | clean (10.11 s) | clean / clean | clean / clean |
| FP16 E4M3, cluster 8 | clean (7.98 s) | clean / clean | clean / clean |
| BF16 E4M3, cluster 16 | clean (18.59 s) | clean / clean | clean / clean |
| FP16 E4M3, cluster 16 large | clean (19.83 s) | clean / clean | clean / clean |
| BF16 E4M3, H1048576 fallback | clean (44.93 s) | clean / clean | clean / clean |
| BF16 E4M3, fully strided | clean (16.00 s) | review / review | review / review |
| production BF16 E4M3, M32 H4096 | clean (3.60 s) | clean / clean | clean / clean |
| production BF16 E4M3, M64 H8192 | clean (5.38 s) | clean / clean | clean / clean |

All 65 checker cells matched their declared verdicts. The three tail/strided cases make the upstream checkers
conservatively materialize masked register bytes with zero and return `review`; original and erased-port
diagnostics agree. They are recorded expectations, not MK exceptions.

NumSim does not yet support global `float8_e5m2` buffers. E5M2 therefore remains covered by structural and
future GPU cases, while checker and cost cases use E4M3. This is a frontend model limitation, not a kernel
failure. No synchronization or arithmetic defect was found in the pinned original, and this migration makes no
repair to its computation.

The accepted large production checker cells take 3.6--5.4 seconds. The intentionally extreme million-element
fallback takes about 45 seconds because the native checker analyzes its rolled-loop event stream; its traced IR
is only about 45 KiB. The long run is therefore checker work, not compilation of an H-sized expansion.

## Permission and completion model

Each source row receives independently named per-thread input reads, residual writes, weight reads, FP8 output
writes, optional staging fragments, and reduction scratch. Invalid runtime rows receive empty global slices.
Launcher identities include the source thread, preventing equal weight or scale reads from being conflated.

In a cluster, every statistics warp gives each real four-byte partial through `sums` after the target-completed
remote store. The reduce task takes its local partial array at the source mbarrier wait. The closing source
rendezvous orders statistics/reduction before normalization and quantization. This metadata follows the real
completion and barrier events; it does not add an instruction.

## Soundness controls

| Injected omission | Frontier | MK result |
|---|---|---|
| scale task's launch take | H64 | error |
| target-completed give of a remote four-byte partial | cluster 2 | error |
| reduce task's `sums` take | cluster 2 | error |
| output task's launch take | H64 | error |

All four transient patches changed the traced structure and matched their declared error verdicts.

## Checker cost

The cost run started at load 9.75; recorded case loads were 5.1--9.4, below the required threshold of 30. Every
case ran alone with 16 workers and was clean. `Floor` is NumSim on the erased program and `count` is MK's
count-only engine. For cost only, the dynamic row grid is bound to the equivalent static `ceildiv(M, rows)`;
every input still passes `runtime_M=M`.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| rows | M=2, H=4096 | 0.022 s | 0.124 s | 0.023 s | 5.61 |
| rows | M=32, H=4096 | 0.106 s | 0.293 s | 0.114 s | 2.76 |
| rows | M=98, H=4096 | 0.201 s | 0.924 s | 0.205 s | 4.59 |
| hidden | M=32, H=1024 | 0.097 s | 0.141 s | 0.090 s | 1.45 |
| hidden | M=32, H=4096 | 0.137 s | 0.294 s | 0.119 s | 2.15 |
| hidden | M=32, H=8192 | 0.140 s | 0.586 s | 0.149 s | 4.18 |

Total MK wall-time exponents are 0.31 and 1.02 on the row intervals, and 0.53 and 1.00 on the hidden intervals.
Thus measured checking is at most approximately linear on both axes, with no compile-size expansion.

Row-series calls grow linearly with M. `ledger` is the principal superlinear bookkeeping term: alpha/beta are
1.00/0.70 then 1.00/0.21, for aggregate exponents 1.70 and 1.21. It maintains and looks up linearly more
permission/share state per launch; at M=98 it is the largest aggregate CPU term at 4.77 seconds, followed by
`intra_give` at 2.40 seconds and `intra_access` at 0.72 seconds. The falling beta shows a small-launch and
concurrency transition rather than an accelerating kernel algorithm.

On the hidden axis, source tiling changes from four rows of 32 threads at H=1024, through two rows of 64, to one
row of 128 at H=8192. `intra_give` is persistently superlinear: alpha+beta is 1.37 then 1.81. Each give resolves
history classes covering a larger ownership region, the known RMSNorm checker behavior documented in
the cost model (docs/development/porting.md §3.6); at H=8192 it totals 2.66 CPU seconds. `ledger` is
1.66 on the first transition but
falls to 1.02 on the second, so its hidden-axis spike is not sustained. `intra_sync` reaches 1.23--1.24 and the
remaining local positive betas are smaller transition effects.

These are reasonable costs of the current checker data structures and optimization opportunities, not
superlinear GPU-kernel work. The model is reliable here for counters and attribution. With only three points per
series and no held-out fourth size, it does not independently establish predictive error or justify long-range
extrapolation of every local exponent.

## GPU correctness

<!-- gpu -->
Not run: PyTorch reports CUDA unavailable and zero devices. The GPU matrix covers all 781 non-PDL source
configurations; every non-PDL benchmark label is already included, so `GPU_BENCH_CASES` adds none.
<!-- /gpu -->
