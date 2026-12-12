# FlashInfer Rubin gathered grouped GEMM validation report

Accepted offline on 2026-11-16 for `sm_107a`.  Final structural, checker, fault, and cost evidence is in:

```text
.scratch/migration-results/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/run-2026-11-16T023935.799598+0000.json
.scratch/migration-results/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/run-2026-11-16T023937.439746+0000.json
.scratch/migration-results/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/run-2026-11-16T023932.969817+0000.json
.scratch/migration-results/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/run-2026-11-16T023613.023977+0000.json
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`e6691604653c90b0a361399a28b8b3b95ceb2eb7098e0d4ca84f2de75a3cc9ec`, exactly matching the pinned TIRx
kernels source.  All 7/7 structural cases have the declared difference from the source after marker erasure.
The differences are the expanded `Pipeline` helpers, isolated per-lane `alpha` loan, and the three source
repairs documented in `plan.md`.  The matrix covers K and N multistage loops, ragged and empty-edge routing,
the nine-expert materialized-gather branch, persistent-grid reuse, and PDL.

IR materialization remains fixed-size across the input frontiers:

| Frontier | Source chars | Port chars | Source build | Port build |
|---|---:|---:|---:|---:|
| tiny, no PDL | 251,088 | 338,633 | 0.320 s | 0.539 s |
| K multistage | 251,119 | 339,497 | 0.407 s | 0.494 s |
| N multitile | 251,126 | 339,504 | 0.319 s | 0.494 s |
| empty-edge experts | 251,118 | 339,496 | 0.319 s | 0.494 s |
| nine-expert materialized gather | 248,976 | 336,649 | 0.321 s | 0.499 s |
| balanced persistent grid | 251,104 | 338,736 | 0.318 s | 0.492 s |
| tiny, PDL | 251,183 | 338,854 | 0.319 s | 0.497 s |

The port has a fixed roughly 35% marker/decomposition overhead, but increasing K, N, expert count, routed rows,
or persistent work does not expand the generated program.  The largest case is 339,504 characters and every
case materializes in at most 0.54 seconds.

## Decomposition and source repairs

The port retains the production kernel's 20 warps, eight-stage A/B/scale rings, four-stage transformed-scale
ring, two-stage accumulator/work rings, nine output stages, 332,800-byte shared allocation, and 576-column
TMEM allocation.  Gather, scale-transform, MMA, scheduler, and epilogue tasks carry their exact global, shared,
TensorMap, and TMEM regions through the physical source handoffs.

Three source ordering defects are repaired:

- the final `wait_group.read 0` becomes a full `wait_group 0`, so global output writes complete before exit;
- the transformed-scale giver fences its completed `tcgen05.st` before publishing through its mbarrier;
- every epilogue lane fences its completed `tcgen05.ld` before the accumulator handoff and TMEM deallocation.

The source's collective output task made all 128 epilogue threads compete to return one `alpha` read loan.  The
port follows the repository's grouped-GEMM pattern and loads that read-only parameter in a per-lane task just
before the output task.  Arithmetic, descriptors, routing, stages, and output layout are unchanged.

## Checker matrix and soundness controls

All 15/15 checker cells are clean: three frontiers each pass MK, source Racecheck/Synccheck, and
marker-erased-port Racecheck/Synccheck.  Final concurrent MK wall times are 3.83, 4.01, and 4.61 seconds for the
tiny, K-multistage, and routing-tail frontiers.  There are no incomplete, review, crash, or timeout verdicts.

| Injected fault | MK diagnostic |
|---|---|
| remove scheduler route take | uncovered expert-index read |
| remove gathered-A source take | uncovered async-group source read |
| remove output take | uncovered bulk destination write |
| restore final read-only wait | output give is unordered with the bulk global write |
| remove transformed-scale TMEM fence | unordered `tcgen05.st` / MMA scale read |
| remove accumulator TMEM fence | deallocation does not observe completed `tcgen05.ld` work |

All 6/6 transient mutations changed the traced structure and matched the declared error verdict.

## Checker cost model

All 6/6 cost cells are clean.  `Floor` is NumSim on the marker-erased port and `Count` is MK's count-only
engine.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| K tiles | 1 | 0.073 s | 0.189 s | 0.053 s | 2.59 |
| K tiles | 4 | 0.086 s | 0.489 s | 0.090 s | 5.70 |
| K tiles | 9 | 0.125 s | 1.019 s | 0.156 s | 8.12 |
| N tiles | 1 | 0.089 s | 0.184 s | 0.053 s | 2.07 |
| N tiles | 4 | 0.174 s | 0.305 s | 0.154 s | 1.75 |
| N tiles | 16 | 0.490 s | 1.007 s | 0.534 s | 2.05 |

Total MK wall-time exponents are 0.69 and 0.90 on consecutive K intervals, and 0.37 and 0.86 on the N
intervals.  There is no material superlinear attribution term; the only value above one is `intra_take` at
1.000033 on the last N interval, which is numerical noise at this precision.  The increasing K-axis MK/floor
ratio reflects real linear marker and permission work while the marker-erased floor grows only mildly.

The model is reliable for the measured range: its event drivers and permission histories follow the expected
K/N tile counts, and count-only and full MK remain sublinear in input size.  With only three points per axis it
is not an independent long-range extrapolation test.

## GPU correctness and performance

Not run: PyTorch reports CUDA unavailable and zero devices in this environment.  The pending SM107 matrix
retains all seven source correctness configurations plus a tiny no-PDL case, and all 51 source benchmark
profiles.  Both packed FP4 output and E4M3 scale output are poisoned before launch and compared byte-for-byte
with FlashInfer; repeat launches also check determinism.
