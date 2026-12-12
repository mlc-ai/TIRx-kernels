# DeepGEMM SM100 TF32 HC prenorm GEMM validation report

Accepted offline on 2026-11-15 with the standalone-TIRx toolchain pinned in `toolchain.toml` and target
`sm_100a`. Evidence is under
`.scratch/migration-results/deepgemm_sm100_tf32_hc_prenorm_gemm/`. The accepted checker scope is
`enable_pdl=False`; the source-faithful PDL path remains in `program.py` and is reserved for GPU comparison.
CUDA could not initialize locally, so GPU correctness remains pending.

## Source and structural verification

`original.py` has SHA-256
`0f582095c7dca78d069db46d3537471c71b7bb415116d53f25619f3c682280bf`, exactly matching the pinned source.
All seven structural cases produced the declared inequality after marker erasure: the differences are only the
TCGEN/proxy ordering repairs in [plan.md](plan.md). The checker traces a transient no-PDL specialization of the
unchanged snapshot so both sides omit the launch attribute and `griddepcontrol.wait`.

The generated program IR remains bounded at roughly 42--43 KiB across K=64, K=256, K=1024, K=1280, split-tail,
multi-M, and N=32 cases. K-stage loops remain loops; there is no input-sized Python/TIR expansion or compile-size
growth.

## Checker matrix

MK checks `program.py`; upstream Racecheck and Synccheck check the no-PDL pinned source and marker-erased port.

| Frontier | MK wall | Original Race/Sync | Erased port Race/Sync |
|---|---:|---|---|
| short K=64, x1 deposit | clean (3.05 s) | clean / clean | clean / clean |
| K=256, x1, no wrap | clean (3.09 s) | clean / clean | clean / clean |
| M=65 K=1024, x1, wrap | clean (3.49 s) | **error** / clean | clean / clean |
| K=1280, x8, wrap | clean (3.33 s) | **error** / clean | clean / clean |
| M=65 K=1408 split 3 tail | clean (3.40 s) | clean / clean | clean / clean |
| M=137 K=2048 split 2 | clean (3.73 s) | **error** / clean | clean / clean |
| N=32 K=1280 | clean (3.35 s) | **error** / clean | clean / clean |
| production M64 K28672 split 112 | clean (5.29 s) | clean / clean | clean / clean |
| production M576 K16384 split 16 | clean (12.19 s) | **error** / clean | clean / clean |

All 45 cells matched their declared verdicts. The production frontiers retain their full source grids. Their
longer checker time comes from executed CTAs and K stages, while their traced IR stays about 43 KiB.

## Defects of the original

The pinned TIRx source omitted four TCGEN thread-proxy fences that exist in pinned DeepGEMM: after the
cast-empty, cast-full, and output-ready waits, and before cast-full arrival. MK on the no-PDL original reports an
unordered cast-TMEM write/read even at K=256. The port restores the instructions at the upstream sites.

Both sources also omit the epilogue lanes' `tcgen05.fence::before_thread_sync` before the 128-thread barrier and
warp-1 TMEM deallocation. The port adds that fence at the barrier. Current upstream Racecheck and Synccheck do
not diagnose either TCGEN issue; the clean original verdicts on non-wrapping frontiers expose that coverage gap.
MK's dedicated TCGEN/lifetime checks and the three fence controls do diagnose them.

When the shared ring wraps, generic `ldmatrix` reads are not ordered before a later async-proxy TMA overwrite.
The same missing bridge is present in pinned DeepGEMM. Racecheck rejects every wrapping original frontier and
accepts the erased repaired port; Synccheck remains clean. The minimal repair is
`fence.proxy.async.shared::cta` in the loader, after a reused slot's empty wait and before its TMA (before every
cast-full publication it cost 9-11%). Removing it makes MK reject the wrapping control.
Per user instruction, this migration does not write the separate `verifier-bug-cases` branch.

## Permission and completion model

Each TMA input rectangle travels with its destination shared slot through target-completed `smem_full`; only the
cast task that observes that completion returns the global source permission. Cast/shared rings return through
tcgen05-completed links. Output TMEM fragments reach four staging tasks through `output_ready`, and their
disjoint shared rows join at the source's 128-thread barrier through `output_staged`. The elected TMA output
store retains its asynchronous source and destination ownership until launch completion.

This is why the earlier checker complaint was bookkeeping, not an implementation race introduced by the port:
the source had real completion/barrier events, but the first draft returned permissions before those events.

## Soundness controls

| Injected fault | Frontier | MK result |
|---|---|---|
| remove `smem_empty` take | K=256 | error |
| remove target-completed `smem_full` take | K=256 | error |
| remove `cast_empty` take | K=256 | error |
| remove `cast_full` take | K=256 | error |
| remove `output_ready` take | K=256 | error |
| remove output rendezvous take | K=256 | error |
| remove MMA after-thread-sync | K=256 | error |
| remove cast before-thread-sync | K=256 | error |
| remove output lifetime before-thread-sync | K=256 | error |
| remove generic-to-async shared proxy fence | M=65 K=1024 | error |

All ten transient source patches changed the traced structure and matched their expected error verdicts.

## Checker cost

The six cost cases ran one at a time with 16 workers at recorded loads 6.7--16.9, below the threshold of 30.
Every case was clean. `Floor` is NumSim on the erased program and `count` is MK count-only.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| rows | M=128, K=16384 | 0.402 s | 0.884 s | 0.718 s | 2.20 |
| rows | M=256, K=16384 | 0.536 s | 1.457 s | 0.965 s | 2.72 |
| rows | M=576, K=16384 | 0.878 s | 2.652 s | 1.308 s | 3.02 |
| hidden | M=13, K=7168 | 0.361 s | 1.336 s | 0.465 s | 3.70 |
| hidden | M=13, K=7680 | 0.381 s | 1.429 s | 0.496 s | 3.75 |
| hidden | M=13, K=28672 | 1.400 s | 5.245 s | 1.794 s | 3.75 |

Total MK exponents are 0.72 and 0.74 on the row intervals, and 0.97 and 0.99 on the hidden intervals. The hidden
axis therefore tracks both the floor (0.77/0.99) and count-only engine (0.93/0.98) approximately linearly. The
row axis is sublinear in M because these production configurations reduce `num_splits` as M grows; the number of
CTAs remains near the hardware occupancy target while each CTA contains more K stages.

`intra_give` is the sustained locally superlinear term on the row series: alpha/beta are 0.68/0.39 and
0.74/0.42, for aggregate exponents 1.07 and 1.16. `intra_sync` reaches 1.11 on the second interval and `ledger`
reaches 0.91/0.98, above count-only growth. These are reasonable consequences of the changing split geometry:
fewer splits put longer K-stage histories and more handoffs inside each CTA/task, increasing both call count and
per-call history work. At M=576 the largest aggregate terms are ledger (6.25 s CPU), async (5.50 s), give
(4.50 s), and access (3.74 s), while total wall time remains sublinear.

The short K=7168-to-7680 interval reports large betas for a few tiny terms because their aggregate clocks move by
one millisecond; it is timer quantization, not a credible power law. Across K=7680-to-28672, only `intra_enter`
and `pipeline` reach about 1.22, but each totals only 10 ms at the largest point. The dominant hidden terms and
total wall time remain linear. Thus the model is accurate for operation counts and useful for attribution here;
three points and millisecond term clocks do not justify extrapolating every local beta as a predictive exponent.

## GPU correctness

<!-- gpu -->
Not run: PyTorch reports CUDA unavailable and zero devices. The GPU matrix retains PDL=true on both sides and
covers all 49 source correctness configurations plus four legacy benchmark configurations.
<!-- /gpu -->
