# Report: persistent block-scaled GEMM with an AMAX reduction

The checks of [plan.md](plan.md), run on 2026-11-14 with the standalone-TIRx toolchain pinned in `toolchain.toml`
(tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker (`MK_CHECKER=sep`).
Checker evidence: `python -m mvtools.accept cudnn_sm100_dense_blockscaled_gemm_persistent_amax --stages verify
checkers faults --timeout 300 --workers 16 --jobs 12`
(`.scratch/migration-results/cudnn_sm100_dense_blockscaled_gemm_persistent_amax/`). The local GPUs could not
initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `persistent-149-work` and `persistent-149-work-n256` | pass (plan.md) |

Generated CUDA of `perf03_m4096_n4096_k4096` (fp4, t128x128, 2x1 cluster), call sites per instruction (port −
original):

| Original | Port | Reason |
|---|---|---|
| A speculative `try_wait.acquire.cta` before each wait loop (5) | the wait loop alone (`mbarrier_wait`, +5) | takes wait with their contract's loop (plan.md) |
| `expect_tx` before the TMA loads | `expect_tx` after them | the arming give closes the issuing task |
| two `wait_group.read 0` after the closing barrier | one `wait_group 0` before it | change 1 |
| — | +1 `tcgen05.wait::ld` | change 2 |
| — | +1 `fence::before_thread_sync`, +1 `bar.sync` before the elected `acc_empty` arrival, +2 `fence::after_thread_sync` | change 3 |

The `tcgen05.mma`, `tcgen05.commit` and `tcgen05.cp` instructions are identical.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased (the code that runs). All 24 frontiers are clean under MK (0.9–12 s per frontier, 16 workers, 12 at once):

| Frontiers | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|
| 16 (released modes, tails, `persistent-149-work`, 1024³ and two 2048³ inputs) | clean | clean |
| 3 where a CTA reuses an accumulator stage (`persistent-297-work`, `persistent-149-work-n256`, 2048³ 4x4) | Racecheck review, Synccheck clean | clean |
| 5 with a `float8_e5m2` operand or output | crash: no `float8_e5m2` TensorMap upstream | same |

- Review: an epilogue `tcgen05.ld` and the MMA that rewrites the stage are ordered only through a register
  dependency (change 2). Once Racecheck finds one, its other workers stop and report an incomplete analysis, which
  may come first: the expected verdict is review or incomplete.
- On the large frontiers Racecheck sometimes reports an incomplete analysis when many checks share the machine
  (`retired_records_unobserved`: an access record it has already retired; 1 of 12 concurrent runs of the same
  frontier); the expected verdict there is clean or incomplete.

The original's defects are those of `cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant` (changes 1–3);
`docs/verifier-bug-cases` records them for that kernel.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| final `wait_group.read 0` (the original) | persistent-149-work | error: the output window's give is not after the bulk store's global write |
| no `tcgen05.wait::ld` | persistent-297-work | error: the next MMA's TMEM write unordered with the `tcgen05.ld` |
| no `fence::before_thread_sync` before the `acc_empty` arrival | persistent-297-work | error: same |

## GPU correctness and performance

<!-- gpu -->
Not run: CUDA could not initialize on the local machine (GPU 2 at `0000:52:00.0` reports Unknown Error, which fails
`cuInit` for every process). The GPU test (`tests/examples/test_cudnn_sm100_dense_blockscaled_gemm_persistent_amax.py`:
all `CONFIGS` and the 4096³ `BENCH_CONFIGS`, outputs and AMAX byte for byte) and the paired timing are pending. The
accepted port measured 1.000 (0.999–1.002) of the original.
<!-- /gpu -->

## Checker cost model

the cost model (docs/development/porting.md §3.6). The 4x4-cluster mode (e4, t128x128, FP32 output) at M = N = K, 16 workers; the floor
runs the port with its markers erased.

| Size | Floor | Checker | Count-only | Terms (CPU s) | Checker / floor |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.87 s | 2.31 s | 0.97 s | 5.0 | 2.64 |
| 2048 | 4.15 s | 9.20 s | 7.97 s | 23.7 | 2.21 |
| 4096 | 23.81 s | 60.11 s | 27.96 s | 161.6 | 2.52 |

- **Growth.** Exponents from 1024 to 4096: floor 2.38, checker 2.35, count-only (`gamma`) 2.43. Terms over 5% at
  4096 (share, `alpha` / `beta`): `intra_async` 35% (2.85 / -0.39), `fragments` 14% (2.91 / 0.15), `intra_access`
  9% (1.99 / 0.01), `dispatch` 8%, `intra_sync` 8%, `intra_give` 7%, `occurrence` 7%, `ledger` 5% (2.88 / 0.31).
- **Ratio.** The count-only time is the floor's (a launch of up to nine 16-CTA clusters), and the terms grow like
  the engine: the checker stays at 2.2 to 2.6 times the floor. `P_eff` is not resolved here: the checker minus
  count-only time (1.2 to 32 s) is within the floor's run-to-run variation (23.8 and 28.1 s at 4096).
- **Prediction.** `c_e` at 2048 times `n_e` at 4096 gives 159.7 CPU s against 161.6 measured (-1%).
