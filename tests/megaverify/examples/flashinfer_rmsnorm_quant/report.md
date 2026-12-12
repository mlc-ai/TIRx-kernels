# FlashInfer quantized RMSNorm validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence is under `.scratch/migration-results/flashinfer_rmsnorm_quant/`. The accepted scope is
`enable_pdl=False` as requested. CUDA could not initialize locally, so GPU numerical correctness remains
pending.

## Source and structural verification

`original.py` has SHA-256
`3a69c8d916fc94f1a9b118df5a87845dee092cdcd687d838b2b890a9d5fbe8e9`, exactly matching the source at pinned
TIRx-kernels commit `7ab6f5252dcb27563680c3d140169e4cef6e49b3`.

All ten structural cases passed. Six single-CTA cases marker-erase exactly to the pinned source, covering
subwarp, vector tail, multiwarp reduction, the synchronous vec1 path, the no-async capacity path, and fully
strided input/output. Four cluster cases cover 2/4/8/16 CTAs and H through 1,048,576. Their only approved
difference is splitting the source shared-byte allocation at the final eight-byte transaction mbarrier; total
storage, byte offsets, PTX, and ordering are unchanged.

Program IR is about 38 KiB at H=64, 238 KiB at H=4096, 652 KiB at H=131072, and 658 KiB at H=1,048,576. The
pinned source itself is about 29, 189, 609, and 612 KiB at those points. The source unrolls at most 32 vector
blocks per thread; permission sets above eight blocks use `mk.permission.each`. Thus the port adds about 7% at
the large plateau and does not expand with H after the source's own bounded 32-block specialization.

## Checker matrix

MK checks `program.py`; upstream Racecheck and Synccheck check both the pinned original and marker-erased port.

| Frontier | MK wall | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| FP16 E4M3, M16 H64 | clean (3.10 s) | review / review | review / review |
| BF16 E4M3, M8 H66 vector tail | clean (3.44 s) | review / review | review / review |
| FP16 E4M3, M3 H16385 synchronous vec1 | clean (11.29 s) | review / review | review / review |
| FP16 E4M3, M1 H131072 cluster 2 | clean (24.66 s) | review / review | review / review |
| BF16 E4M3, M19 H500 fully strided | clean (3.27 s) | review / review | review / review |
| production BF16 E4M3, M32 H4096 | clean (4.10 s) | review / review | review / review |
| production FP16 E4M3, M989 H111 strided input | clean (6.77 s) | review / review | review / review |

All 35 checker cells matched their declared verdicts. MK is clean in every case. The upstream checkers
materialize source register/shared values that are intentionally undefined for unused FP8-pair halves or
inactive lanes with zero, and conservatively return `review`; original and erased-port diagnostics agree. This
is a numerical-model limitation, not a synchronization exception or a source race. E5M2 global buffers remain
outside NumSim support and are covered by structural and future GPU cases.

An exploratory 14-case run included redundant cluster4/8/16 and large hidden cases. It also passed MK but
produced 2.3 GiB of repeated upstream review diagnostics. The accepted matrix retains the largest distinct
contracts and real large-row/large-H shapes while avoiding diagnostics with no additional semantic coverage;
its evidence is 427 MiB. The million-element specialization remains covered structurally and by the GPU matrix.

## Permission and completion model

Each thread reads the scalar output scale through its own launch loan. `statistics` owns exact valid-row input
fragments, read-only weight fragments, optional shared staging fragments, and the row's single-CTA reduction
scratch. Invalid runtime rows receive empty global slices. `normalize_quantize` reacquires staging and owns the
exact FP8 output fragments.

For a cluster, each sending lane takes precisely one remote four-byte partial per destination CTA. The source
`st.async` gives that fragment to `sums` with target completion. `reduce` takes only after the source transaction
mbarrier wait, reads its lane's subset of completed partials, and returns them to launch. The arming give owns no
data. Thread-local rstd and packed values remain in source program order and need no memory handoff.

## Soundness controls

| Injected omission | Witness | MK result |
|---|---|---|
| scalar scale launch take | H64 | error |
| input-fragment launch take | H64 | error |
| target-completed partial give | cluster 2 | error |
| mbarrier partial take | cluster 2 | error |
| output-fragment launch take | H64 | error |

All five transient patches changed the traced structure and matched their declared error verdicts.

## Checker cost

The run started at load 6.91; recorded case loads were 3.7--6.4, below the required threshold of 30. Every case
ran alone with 16 workers and was clean. `Floor` is NumSim on the marker-erased program and `count` is MK's
count-only engine. For cost only, the dynamic row grid is bound to its equal static extent.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| rows | M=1, H=4096 | 0.062 s | 0.103 s | 0.026 s | 1.66 |
| rows | M=32, H=4096 | 0.646 s | 0.341 s | 0.263 s | 0.53 |
| rows | M=128, H=4096 | 2.406 s | 1.490 s | 0.989 s | 0.62 |
| hidden | M=32, H=1024 | 0.218 s | 0.156 s | 0.115 s | 0.71 |
| hidden | M=32, H=4096 | 0.676 s | 0.327 s | 0.265 s | 0.48 |
| hidden | M=32, H=8192 | 1.188 s | 0.766 s | 0.533 s | 0.64 |

Total MK wall-time exponents are 0.34 and 1.06 on the row intervals, and 0.54 and 1.23 on the hidden intervals.
The 32-to-128-row result is near linear; its largest local superlinear term is `ledger` at 1.40, followed by
`intra_enter` at 1.23. The event counts are linear, while each ledger lookup sees more accumulated row/share
state. At M=128 the ledger totals 7.50 CPU seconds across workers and `intra_give` 2.47 seconds, but parallel MK
wall remains 1.49 seconds.

H=4096 to H=8192 is a real checker superlinear interval, not an IR-size expansion. Threads per row change from
64 to 128 and rows per CTA from two to one, so a fixed M launches twice as many CTA/thread participants even
though both specializations have eight vector blocks per thread. `intra_give` has aggregate exponent 1.64 and
grows from 0.60 to 1.87 CPU seconds; `ledger` is 1.32 and grows from 1.12 to 2.81 seconds; `intra_sync` is 1.19.
The give path resolves history classes and participant snapshots over the larger row task, the known RMSNorm
checker behavior documented in the cost model (docs/development/porting.md §3.6). These terms are
reasonable optimization targets in checker bookkeeping, not superlinear GPU-kernel work.

The separated model is reliable for exact event counters and for attributing the observed bend to give/ledger
rather than compilation. It is not independently predictive here: each series has only three points and no
held-out fourth size, and the NumSim floor is a measured baseline rather than a fitted wall prediction. Local
exponents across the discrete launch-topology transition should not be extrapolated to larger H; source and port
IR already plateau by H=131072.

The wall-clock acceptance process spends roughly a minute constructing/transpiling the independently isolated
189--238 KiB H4096 specializations around each cost cell; this setup is outside the recorded checker wall. It is
source-specialization overhead, independent of runtime M, rather than row-sized expansion.

## GPU correctness

<!-- gpu -->
Not run: PyTorch reports CUDA unavailable and zero devices. The GPU matrix covers all 779 non-PDL source
configurations; every non-PDL benchmark label is already included, so `GPU_BENCH_CASES` adds none.
<!-- /gpu -->
