# Report: persistent block-scaled GEMM with interleaved SwiGLU and quantized output

The checks of [plan.md](plan.md), run on 2026-11-14 with the standalone-TIRx toolchain pinned in `toolchain.toml`
(tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker (`MK_CHECKER=sep`).
Checker evidence: `python -m mvtools.accept cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant
--stages verify checkers faults --timeout 300 --workers 16 --jobs 12`
(`.scratch/migration-results/cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant/`). The local
GPUs could not initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `amax_m272_n320_k320_*` and `cta2_l2_*_t256x128_c2x1_*` | pass (plan.md) |

Generated CUDA of `perf01_m4096_n4096_k4096` (fp4, CTA pairs t256x256, 2x1 cluster), call sites per instruction
(port − original):

| Original | Port | Reason |
|---|---|---|
| A speculative `try_wait.acquire.cta` before each wait loop (5) | the wait loop alone (`mbarrier_wait`, +4) | takes wait with their contract's loop (plan.md) |
| `expect_tx` on the local barrier before the TMA loads | `mapa` of the leader's barrier and `expect_tx` after them | the arming give closes the issuing task |
| two `wait_group.read 0` after the closing barrier | one `wait_group 0` before it | change 1 |
| — | +1 `tcgen05.wait::ld`, +1 `__syncwarp` | change 2 |
| — | +1 `fence::before_thread_sync`, +2 `fence::after_thread_sync`; `acc_empty` `arrive.relaxed.cluster`, `try_wait.relaxed.cluster` / `.acquire.cluster` in place of `arrive.shared::cluster` / `try_wait.parity.shared` | change 3 |
| `tmem_dealloc` handshake at `.cta` | `arrive.relaxed.cluster`, `try_wait.relaxed.cluster` | change 4 |

The `tcgen05.mma`, `tcgen05.commit` and `tcgen05.cp` instructions are identical (`cta_group::2` with pairs).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased (the code that runs). All 68 frontiers are clean under MK (1.0–18 s per frontier, 16 workers, 12 at once):

| Frontiers | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|
| 31 (27 released configurations; 1024³ and 2048³ t128x128 c1x1 and t256x128 c2x1) | clean | clean |
| `persistent-128-297-rows-n128`, `persistent-pair-223-rows-n128` (a CTA reuses an accumulator stage) | Racecheck review, Synccheck clean | clean |
| 5 with 32-element scale blocks and an FP8 C | review: uninitialized read | same |
| 9 with an FP32 C (with `persistent-128-149-rows` and the 4x4 large inputs) | incomplete: TensorMap swizzle enum 4 unsupported | same |
| 21 with a `float8_e5m2` operand or output | crash: no `float8_e5m2` TensorMap upstream | same |

- Accumulator review: an epilogue `tcgen05.ld` and the MMA that rewrites the stage are ordered only through a
  register dependency (change 2). Once Racecheck finds one, its other workers stop and report an incomplete
  analysis, which may come first: the expected verdict is review or incomplete.
- Uninitialized read: each subtile pair converts all four of the tile's SFC scales, three of which later pairs
  have not computed yet. Only the current pair's scale is used, so the outputs do not depend on them; the port
  computes the same.
- With both an FP32 C and a `float8_e5m2` TensorMap the first TensorMap upstream reaches decides between crash and
  incomplete.
- On the large frontiers Racecheck sometimes reports an incomplete analysis when many checks share the machine
  (`retired_records_unobserved`: an access record it has already retired; 1 of 12 concurrent runs of the same
  frontier, clean alone); the expected verdict there is clean or incomplete.

The original's defects are those of `cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant` (changes 1–4);
`docs/verifier-bug-cases` records them for that kernel.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| final `wait_group.read 0` (the original) | `amax_m272_n320_k320_*` | error: the AB12 and C windows' give is not after the bulk store's global write |
| no `tcgen05.wait::ld` | persistent-128-297-rows-n128 | error: the next MMA's TMEM write unordered with the `tcgen05.ld` |
| no `fence::before_thread_sync` before the `acc_empty` arrival | persistent-128-297-rows-n128 | error: same |
| CTA-scope `acc_empty` | persistent-pair-223-rows-n128 | error: cross-CTA handoff narrower than cluster scope (M-scope) |
| commit links without `cta_group` (`tcgen05.commit.cta_group::1`) | `cta2_l2_*_t256x128_c2x1_*` | error: two `.cta_group` values in one kernel |

## GPU correctness and performance

<!-- gpu -->
Not run: CUDA could not initialize on the local machine (GPU 2 at `0000:52:00.0` reports Unknown Error, which fails
`cuInit` for every process). The GPU test
(`tests/examples/test_cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant.py`: all 58
`CONFIGS` and the 4096³ `BENCH_CONFIGS`, outputs byte for byte) and the paired timing are pending. The accepted port
measured 1.004 (0.984–1.021) of the original.
<!-- /gpu -->

## Checker cost model

the cost model (docs/development/porting.md §3.6). The CTA-pair mode (e4, bf16 AB12, f16 C, t256x128, 2x1 clusters) at M = N = K, 16
workers; the floor runs the port with its markers erased.

| Size | Floor | Checker | Count-only | Terms (CPU s) | `P_eff` | Checker / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.29 s | 0.68 s | 0.32 s | 6.2 | 17.3 | 2.35 |
| 2048 | 0.90 s | 4.71 s | 1.14 s | 44.6 | 12.4 | 5.27 |
| 4096 | 3.27 s | 25.01 s | 5.49 s | 295.3 | 15.1 | 7.65 |
| 8192 | 16.28 s | 147.90 s | 34.56 s | 1751.2 | 15.5 | 9.09 |

- **Growth.** Exponents from 1024 to 8192: floor 1.94, checker 2.59, count-only (`gamma`) 2.25. Terms over 5% at
  8192 (share, `alpha` / `beta`): `intra_access` 31% (1.98 / 0.90), `intra_async` 19% (2.78 / -0.45), `ledger` 18%
  (2.83 / 0.22), `fragments` 15% (2.88 / 0.00).
- **`intra_access`.** Its cost per call is 6.6, 22, 39 and 43 us from 1024 to 8192. An epilogue lane's write into
  its staging splits the shadow class that the bulk store's read of the whole swizzled staging left, at O(runs of
  that class); the share of such rewrites rises with the tiles per CTA (under one at 1024, 28 at 8192), and the
  staging bounds the cost.
- **Why the ratio grows.** `fragments`, `ledger` and `intra_async` have `alpha` about 2.8 against `gamma` 2.25:
  their calls (byte fragments of each TMA and MMA, ledger moves) outgrow the engine's work.
- **Prediction.** `c_e` at 4096 times `n_e` at 8192 gives 1771.9 CPU s against 1751.2 measured (+1%); from 2048 to
  4096, -14% (the `intra_access` cost per call had not settled).
