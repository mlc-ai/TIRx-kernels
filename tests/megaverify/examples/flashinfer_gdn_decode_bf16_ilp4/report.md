# FlashInfer BF16 ILP4 GDN decode validation report

Accepted offline on 2026-11-16 for `sm_100a`.  Final structural, checker, fault, and cost evidence is in:

```text
.scratch/migration-results/flashinfer_gdn_decode_bf16_ilp4/run-2026-11-16T030025.661303+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_ilp4/run-2026-11-16T025345.213784+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_ilp4/run-2026-11-16T025246.967642+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_ilp4/run-2026-11-16T025930.820179+0000.json
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`347497b938e550c73dc90e0998012c66a7dca96b4c53d4fb81ca4acf42d99865`, exactly matching the pinned TIRx
kernels source.  The source row and all 10/10 structural cases pass.  After marker erasure every port is
structurally equal to the source; there is no approved source or generated-code difference.

IR materialization stays bounded across token, tile, layout, and accepted-step frontiers:

| Frontier | Source chars | Port chars | Source build | Port build |
|---|---:|---:|---:|---:|
| T1 update | 53,541 | 61,959 | 0.080 s | 0.125 s |
| T1, Q/K L2 off | 47,127 | 55,324 | 0.071 s | 0.088 s |
| T1, tile V=64 | 203,804 | 233,760 | 0.277 s | 0.350 s |
| T2, state only | 66,985 | 81,903 | 0.093 s | 0.133 s |
| T3, cache intermediate | 59,168 | 73,555 | 0.085 s | 0.126 s |
| T8, accepted bound | 74,458 | 94,597 | 0.104 s | 0.157 s |
| T4, flat scatter | 58,771 | 72,592 | 0.083 s | 0.120 s |
| T4, padded scatter | 58,717 | 72,482 | 0.083 s | 0.124 s |
| T4, split padded pools | 58,786 | 72,401 | 0.085 s | 0.120 s |
| T5, accepted scatter | 74,823 | 93,647 | 0.104 s | 0.153 s |

The tile-64 case is larger because both source and port statically unroll more row groups.  Runtime batch and
input sizes do not expand the IR, the largest port is 233,760 characters, and all cases materialize within
0.35 seconds.

## Decomposition

The port keeps each thread's gate constants, token prefetch, four-row recurrent state, optional checkpoint or
scatter destination, and final state commit as exact physical fragments.  It preserves accepted-token bounds,
partial unrolling, Q/K normalization reductions, flat and padded intermediate layouts, split pools, and the
disabled-output/update paths.

For multi-token prefetches, one warp writes shared Q/K/gate data that other warps later read.  The source's CTA
barrier is represented by a rendezvous link: producers publish their writes there and each consumer obtains its
future read shares there.  A launcher is thread-local bookkeeping and cannot legally relay another thread's
pieces.  The rendezvous lowers to the source's existing `cta_sync`, so this is a permission-decomposition fix,
not a kernel repair or an added synchronization.

## Checker matrix and soundness controls

All 60/60 checker cells are clean: twelve frontiers each pass MK, source Racecheck/Synccheck, and marker-erased-port
Racecheck/Synccheck.  MK wall times range from 3.35 seconds for T1 to 12.95 seconds for T8; the larger T2/T4/T5
cases take 9.45--11.02 seconds.  There are no incomplete, review, crash, or timeout verdicts.

The two large frontiers are the original's benchmark extremes (2026-11-16 run, `run-2026-11-16T172151`; 6 checks in parallel, so wall times are higher than above):

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| large_t1_b64_h2_hv4_tv32 (T1, batch 64) | clean 28.1 s | clean | clean |
| large_t8_b16_h2_hv4_tv16 (T8, batch 16, intermediate cache) | clean 28.1 s | clean | clean |

| Injected fault | MK diagnostic |
|---|---|
| remove gate-constant take | uncovered `A_log` read |
| remove prefetch take | uncovered global Q read |
| remove recurrent-state take | uncovered state read |
| remove token-update take | uncovered shared V read |
| remove scatter/checkpoint destination take | uncovered intermediate write |
| remove final-state take | uncovered state write |

All 6/6 transient mutations changed the traced structure and matched the declared error verdict.

## Checker cost model

All 6/6 cost cells are clean.  `Floor` is NumSim on the marker-erased port and `Count` is MK's count-only
engine.  The cost-only factory binds the case's already-known runtime batch value because NumSim cannot
transpile a dynamic launch extent before inputs are supplied; ordinary structural, checker, and GPU paths keep
the dynamic source ABI and launch exactly the same thread set.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| tokens | 1 | 0.146 s | 0.318 s | 0.108 s | 2.18 |
| tokens | 4 | 0.139 s | 0.516 s | 0.157 s | 3.71 |
| tokens | 8 | 0.193 s | 0.818 s | 0.212 s | 4.24 |
| batch | 1 | 0.150 s | 0.530 s | 0.156 s | 3.53 |
| batch | 4 | 0.365 s | 2.519 s | 0.474 s | 6.90 |
| batch | 16 | 1.512 s | 24.792 s | 1.832 s | 16.40 |

Token-series MK exponents are 0.35 and 0.67.  Its only material local exponent above one is `intra_sync` at
1.32 for T4 to T8; total wall time remains sublinear.  Batch-series MK exponents are 1.12 and 1.65 even though
the marker-erased floor reaches 1.03 and count-only reaches 0.98 on B4 to B16.  The event counts are exactly
linear: ledger calls are 456,192, 1,824,768, and 7,299,072.  Their measured time grows from 1.013 to 8.096 to
145.744 seconds, producing attributed ledger exponents 1.50 and 2.09.  This is verifier permission-ledger and
lock/bookkeeping contention across independent CTAs, not kernel work, event-count growth, or IR expansion.

The model is therefore accurate about the source of the measured checker cost, but full-MK batch wall time is
not a faithful complexity proxy for the kernel itself at high CTA counts.  Floor and count-only are the useful
kernel/event scaling controls here.

## GPU correctness and performance

Not run: PyTorch reports CUDA unavailable and zero devices in this environment, while the source requires an
SM100 device.  The pending GPU adapter retains all 67 source configurations, including 48 production benchmark
profiles, and compares state, intermediate state, and output against the pinned source using fresh deterministic
inputs for every launch.
