# FlashInfer fused DIT LayerNorm validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence is under `.scratch/migration-results/flashinfer_fused_dit_layernorm/`. This source has no
PDL path. CUDA could not initialize locally, so GPU numerical correctness remains pending.

## Source and structural verification

`original.py` has SHA-256
`579e77429c14c4bd64ddc071955a82e6f9f728650af3bbdabef114826142432c`, exactly matching the source at pinned
TIRx-kernels commit `7ab6f5252dcb27563680c3d140169e4cef6e49b3`.

All eight structural cases passed. They cover `grgb`, `rss`, and `grss`; batch sizes 1, 2, and 4; optional
residual, input scale, one- and two-dimensional bias/auxiliary layouts; BF16, NVFP4, and MXFP8 outputs; the
129-row scale-tile boundary; destination passing; and 769 rows. Marker erasure restores both source
`bar.sync 0` instructions. The only BF16 difference is an instruction-free conditional shell selecting whether
terminal moment metadata returns to launch or the next batch. Quantized cases additionally contain the
elected-scale-writer repair described below.

Generated program IR is 67--89 KiB across the structural matrix. In particular, the 1-row and 769-row BF16
programs are both about 67 KiB, while the 1-row and 129-row MXFP8 programs are both about 89 KiB. Rows are
represented by the launch grid and permission expressions rather than Python expansion, so neither source size
nor construction size grows with the row count.

## Checker matrix and source defect

MK checks `program.py`; upstream Racecheck and Synccheck check both the pinned original and marker-erased port.

| Frontier | MK wall | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| grgb BF16, batch 1 | clean (3.35 s) | clean / clean | clean / clean |
| grgb BF16, batch 2, persistent input scale | clean (3.50 s) | clean / clean | clean / clean |
| rss BF16, batch 2, no residual | clean (3.39 s) | clean / clean | clean / clean |
| grss BF16, batch 4, alternate layouts | clean (3.83 s) | clean / clean | clean / clean |
| grgb NVFP4, batch 2 | clean (3.55 s) | error / clean | clean / clean |
| rss NVFP4, batch 2, no residual | clean (3.60 s) | error / clean | clean / clean |
| rss MXFP8, batch 2 | clean (3.65 s) | error / clean | clean / clean |
| grss MXFP8, batch 2, input scale | clean (3.56 s) | error / clean | clean / clean |
| grss NVFP4, batch 2 | clean (3.60 s) | error / clean | clean / clean |
| rss MXFP8, 129-row scale boundary | clean (6.89 s) | error / clean | clean / clean |
| production grgb BF16, 768 rows | clean (29.37 s) | clean / clean | clean / clean |

All 55 checker cells matched their declared verdicts. The pinned TIRx source and pinned FlashInfer CUDA at
commit `f2e04400e330fb2debe0bf8730d9424a1d37927f` let every lane in a two-lane NVFP4 or four-lane MXFP8 group
write the same scale byte. Equal values do not remove the write/write race. Upstream Racecheck reports the
defect on every quantized frontier; Synccheck remains clean. The port elects `tid % 2 == 0` for NVFP4 and
`tid % 4 == 0` for MXFP8. The group shuffle already gives each lane the same scale, so this changes neither
the scale value nor quantized output.

The production 768-row BF16 checker is deliberately retained and completes in about 29 seconds. A diagnostic
768-row quantized probe was stopped after roughly seven minutes and about 18 GiB RSS. Its traced program was
still only about 81 KiB; the long phase was native checker event/permission-ledger processing, not compilation
of a row-expanded program. The accepted 129-row quantized case crosses the 128-row scale-storage tile boundary
without making that pathological full-grid checker part of every acceptance run.

## Permission and synchronization model

The 384-thread CTA keeps parameter reads persistent across the runtime batch loop. Each row is divided into
`statistics`, `reduce`, and `normalize` tasks around the two real source barriers. A single rendezvous contract
uses even logical generations for the first `bar.sync 0` and odd generations for the second. It transfers the
12 warp-leader reduction fragments, moment write ownership, and the 384 read shares of the published moments.
For a nonterminal batch, `normalize` returns those read shares through the next even generation; the terminal
batch returns them to launch. This models the physical reuse of barrier zero without inserting a device
instruction.

Thread-local arithmetic remains in its source lane. Global row fragments, residual output, normalized output,
and elected scale bytes have exact per-lane ownership. Each task returns every permission it acquired.

## Soundness controls

| Injected change | Witness | MK result |
|---|---|---|
| remove a statistics launch take | persistent BF16 | error |
| remove the first rendezvous give | persistent BF16 | error |
| remove the second rendezvous take | persistent BF16 | error |
| remove the next-batch moment give | persistent BF16 | error |
| restore all NVFP4 scale writers | NVFP4 | error |
| restore all MXFP8 scale writers | MXFP8 | error |

All six transient patches changed the traced structure and matched their declared error verdicts.

## Checker cost

The run started at load 16.48; recorded case loads fell from 14.3 to 7.4--7.6, below the required threshold of
30. Every case ran alone with 16 workers and was clean. `Floor` is NumSim on the erased program and `count` is
MK's count-only engine. For cost only, the dynamic row grid is bound to the equivalent static row count.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| rows | 1 | 0.025 s | 0.159 s | 0.016 s | 6.32 |
| rows | 32 | 0.253 s | 0.613 s | 0.249 s | 2.42 |
| rows | 129 | 0.933 s | 2.419 s | 0.956 s | 2.59 |
| batch | 1, 8 rows | 0.123 s | 0.374 s | 0.093 s | 3.03 |
| batch | 2, 8 rows | 0.171 s | 0.554 s | 0.118 s | 3.23 |
| batch | 4, 8 rows | 0.178 s | 0.860 s | 0.173 s | 4.83 |

Total MK wall-time exponents are 0.39 and 0.99 on the row intervals and 0.57 and 0.64 on the persistent-batch
intervals. Count-only exponents are 0.79/0.96 and 0.34/0.55. Thus neither measured engine time nor full checker
wall time has a superlinear scaling interval.

There are local superlinear attribution terms. From 1 to 32 rows, `ledger` has aggregate exponent 1.46 and is
the largest such term; fixed startup and the one-row baseline also make dispatch, launcher, pieces, access, and
occurrence range from 1.02 to 1.21. From 32 to 129 rows, the meaningful terms are nearly linear; the reported
1.49 `counter` exponent is based on millisecond-quantized near-zero samples. At 129 rows the dominant CPU sums
are `intra_give` 10.92 s and `ledger` 4.93 s across workers. Their event counts grow linearly with rows, and
their per-call exponents on the larger interval are approximately zero.

Along batch, source work is not proportional to batch alone because parameters and the row launch are shared.
`occurrence` is 1.24 then 1.20, `intra_sync` 1.22 then 1.10, and the first `intra_give` interval is 1.07. These
small local superlinear terms are reasonable consequences of adding two rendezvous generations and recycling
moment shares for each persistent batch item; none makes total wall time superlinear. At batch 4 the largest CPU
sums are `intra_give` 2.79 s and `ledger` 1.28 s.

The model is accurate for event counters and for locating the expensive paths. It also correctly identifies
linear row work and the persistent-batch handoff cost. It is not independently predictive here: there are only
three points per series and no held-out size, and the NumSim floor is a measured baseline rather than a fitted
wall-time prediction. In particular, floor changes only 0.055 exponent from batch 2 to 4 while MK wall changes
0.64, so using the floor alone would understate rendezvous/ledger overhead. Long-range extrapolation of the
small-baseline local exponents is not justified.

## GPU correctness

<!-- gpu -->
Not run: PyTorch reports CUDA unavailable and zero devices. The GPU matrix contains all 43 source
configurations; there are no additional benchmark-only configurations.
<!-- /gpu -->
