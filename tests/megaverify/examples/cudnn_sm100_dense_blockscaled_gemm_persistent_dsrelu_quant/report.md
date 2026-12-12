# Report: persistent block-scaled GEMM with the dSReLU backward epilogue

The checks of [plan.md](plan.md), run on 2026-11-14 with the standalone-TIRx toolchain pinned in `toolchain.toml`
(tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker (`MK_CHECKER=sep`).
Checker evidence: `python -m mvtools.accept cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant --stages
verify checkers faults --timeout 300 --workers 16 --jobs 12`
(`.scratch/migration-results/cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant/`). The local GPUs could not
initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `anchor` and `cluster_cta1_1x1` | pass (plan.md) |

Generated CUDA of `anchor_m4096_n4096_k4096_l1` (fp4, CTA pairs, 2x1 cluster), call sites per instruction (port −
original):

| Original | Port | Reason |
|---|---|---|
| A speculative `try_wait` before each wait loop | the wait loop alone (`try_wait.parity.acquire.cta` without a hint in this K-major mode, the source's `wait_hint`) | takes wait with their contract's loop (plan.md) |
| `expect_tx` before the TMA loads; `c_empty` arrive without a count | `expect_tx` after them; the same arrive with count 1 | the arming give closes the issuing task |
| `wait_group.read 0` after the closing barrier | `wait_group 0` before it | change 1 |
| — | +1 `tcgen05.wait::ld`, +1 `__syncwarp` | change 2 |
| — | +1 `fence::before_thread_sync`, +2 `fence::after_thread_sync`; `acc_empty` `arrive.relaxed.cluster`, `try_wait.relaxed.cluster` / `.acquire.cluster` in place of `arrive.shared::cluster` / `try_wait.parity.shared` | change 3 |
| `tmem_dealloc` handshake at `.cta` | `arrive.relaxed.cluster`, `try_wait.relaxed.cluster` | change 4 |

The `tcgen05.commit` and `tcgen05.cp` instructions are identical (`cta_group::2` with pairs).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased (the code that runs). All 46 frontiers are clean under MK (1.2–11 s per frontier, 16 workers, 12 at once):

| Frontiers | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|
| 36 (released configurations, accepted persistent cases, 1024³ inputs) | clean | clean |
| 8 where a CTA reuses an accumulator stage (5 persistent, 3 at 2048³) | Racecheck review, Synccheck clean | clean |
| `explicit_amax_fp8`, `major_float8_e5m2_kk` | crash: no `float8_e5m2` TensorMap upstream | same |

- Review: an epilogue `tcgen05.ld` and the MMA that rewrites the stage are ordered only through a register
  dependency (change 2). Once Racecheck finds one, its other workers stop and report an incomplete analysis, which
  may come first: the expected verdict is review or incomplete.
- In one run of 12 at once, Racecheck on the marker-erased program reported an incomplete analysis on
  `large_2048_anchor` with no finding; five reruns, four of them at once, are clean.

The original's defects are those of `cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant` without its
out-of-bounds probability load (this kernel guards it); `docs/verifier-bug-cases` records them for that kernel and
for `cudnn_sm100_dense_gemm_persistent_swiglu`.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| final `wait_group.read 0` (the original) | anchor | error: the D window's launch return is not after the bulk store's global write |
| no `tcgen05.wait::ld` | persistent-128-297-rows-n128 | error: the next MMA's TMEM write unordered with the `tcgen05.ld` |
| no `fence::before_thread_sync` before the `acc_empty` arrival | persistent-128-297-rows-n128 | error: same |
| CTA-scope `acc_empty` | persistent-pair-223-rows-n128 | error: cross-CTA handoff narrower than cluster scope (M-scope) |
| commit links without `cta_group` (`tcgen05.commit.cta_group::1`) | anchor | error: two `.cta_group` values in one kernel |

## GPU correctness and performance

<!-- gpu -->
Not run: CUDA could not initialize on the local machine (GPU 2 at `0000:52:00.0` reports Unknown Error, which fails
`cuInit` for every process). The GPU test (`tests/examples/test_cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant.py`:
all 35 `CONFIGS` and the 4096³ `BENCH_CONFIGS`; D and AMAX byte for byte, dprob within the original's tolerance) and
the paired timing are pending. The accepted port measured 0.936–1.056 of the original with CTA pairs (the leader's
MMA K loop about 2 us per tile slower, cause open).
<!-- /gpu -->

## Checker cost model

the cost model (docs/development/porting.md §3.6). `anchor` mode (fp4, t256x256, 2x1 clusters of CTA pairs, two batches) at M = N = K,
16 workers; the floor runs the port with its markers erased.

| Size | Floor | Checker | Count-only | Terms (CPU s) | `P_eff` | Checker / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.69 s | 0.73 s | 0.46 s | 4.4 | 15.7 | 1.06 |
| 2048 | 2.27 s | 3.26 s | 1.78 s | 20.4 | 13.7 | 1.43 |
| 4096 | 7.86 s | 14.70 s | 7.21 s | 108.6 | 14.5 | 1.87 |

- **Growth.** Exponents from 1024 to 4096: floor 1.75, checker 2.16, count-only (`gamma`) 1.99. Terms over 5% at
  4096 (share, `alpha` / `beta`): `fragments` 17% (2.79 / -0.08), `intra_access` 16% (2.00 / -0.01), `intra_async`
  16% (2.68 / -0.20), `ledger` 16% (2.38 / 0.04), `intra_give` 12% (2.22 / -0.09), `dispatch` 8%, `occurrence` 6%.
- **Why the ratio grows.** `fragments`, `intra_async` and `ledger` have `alpha + beta` 2.4 to 2.7 against
  `gamma` 1.99: their calls (byte fragments of each TMA and MMA, ledger moves) outgrow the engine's work, while no
  cost per call grows (`beta` at most 0.13).
- **Prediction.** `c_e` at 2048 times `n_e` at 4096 gives 108.8 CPU s against 108.6 measured (+0%).
