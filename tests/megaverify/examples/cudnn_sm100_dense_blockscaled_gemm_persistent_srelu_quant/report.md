# Report: persistent block-scaled GEMM with squared ReLU

The checks of [plan.md](plan.md), run on 2026-11-14 with the standalone-TIRx toolchain pinned in `toolchain.toml`
(tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker (`MK_CHECKER=sep`).
Checker evidence: `python -m mvtools.accept cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant --stages verify
checkers faults --timeout 300 --workers 16 --jobs 12`
(`.scratch/migration-results/cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant/`). The local GPUs could not
initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `source_anchor` and `source_cluster_cta1_1x1` | pass (plan.md) |

Generated CUDA of `perf03_m4096_n4096_k4096` (fp4, CTA pairs, 2x1 cluster), call sites per instruction (port −
original):

| Original | Port | Reason |
|---|---|---|
| A speculative `try_wait.acquire.cta` before each wait loop (4) | the wait loop alone (`mbarrier_wait`, +2) | takes wait with their contract's loop (plan.md) |
| `expect_tx` on the local barrier before the TMA loads | `mapa` of the leader's barrier and `expect_tx` after them | the arming give closes the issuing task |
| two `wait_group.read 0` after the closing barrier | one `wait_group 0` before it | change 1 |
| — | +1 `tcgen05.wait::ld` | change 2 |
| — | +1 `fence::before_thread_sync`, +1 `bar.sync` before the elected `acc_empty` arrival, +2 `fence::after_thread_sync` | change 3 |
| `acc_empty`: `arrive.shared::cluster` (`.release.cta`), `try_wait.parity.shared` (`.acquire.cta`) | `arrive.relaxed.cluster`; `try_wait.relaxed.cluster` / `.acquire.cluster` | change 3 |
| `tmem_dealloc` handshake at `.cta` | `arrive.relaxed.cluster`, `try_wait.relaxed.cluster` | change 4 |
| unguarded `prob` load | the load under `row < M` | probability guard |

The `tcgen05.commit` and `tcgen05.cp` instructions are identical (`cta_group::2` with pairs).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` at the same inputs. All 52 frontiers
are clean under MK (wall time per frontier, 16 workers):

| Frontiers | MK | Racecheck (original) | Synccheck (original) |
|---|---|---|---|
| 41 `source_*` | clean, 1.0–3.1 s | 29 clean; 6 error; 3 incomplete or error; 3 crash | same |
| `persistent-128-149-rows`, `-256-76-rows`, `-128-149-rows-n128` | clean, 3.7–5.9 s | review | clean |
| `persistent-128-297-rows-n128`, `persistent-pair-223-rows-n128` | clean, 5.8, 5.7 s | review | clean |
| `large_1024_*` (anchor, cta1 1x1, cta2 4x4) | clean, 1.5 / 1.6 / 3.9 s | clean | clean |
| `large_2048_*` | clean, 3.8 / 4.5 / 6.6 s | clean / clean / review | clean |

- Error (6: `source_cluster_cta2_4x{1,2,4}`, `source_tail_cta2_n192`, `source_tail_m`, `source_tail_mnk_l2`): an
  out-of-bounds load of `prob` ("pointer byte range [2048, 2052) exceeds 2048 bytes"), the guard of plan.md. On
  `source_cluster_cta1_4x{1,2,4}` the same load passes every buffer and the verdict is error or incomplete ("integer
  address without binding") by which warp reaches it first.
- Review (6): an epilogue `tcgen05.ld` and the MMA that rewrites the stage are ordered only through a register
  dependency (change 2); it shows wherever a CTA reuses an accumulator stage.
- Crash (3): the upstream TensorMap model has no `float8_e5m2`.

Upstream Racecheck and Synccheck on the marker-erased program (the code that runs) are clean on all 49 frontiers
they run; the other 3 crash as on the original (`float8_e5m2`). The out-of-bounds loads and the load reviews are
gone.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| final `wait_group.read 0` (the original) | source_anchor | error: the outputs' launch return is not after the bulk store's global write |
| no `tcgen05.wait::ld` | persistent-128-297-rows-n128 | error: the next MMA's TMEM write unordered with the `tcgen05.ld` |
| no `fence::before_thread_sync` before the `acc_empty` arrival | persistent-128-297-rows-n128 | error: same |
| CTA-scope `acc_empty` | persistent-pair-223-rows-n128 | error: cross-CTA handoff narrower than cluster scope (M-scope) |
| commit links without `cta_group` (`tcgen05.commit.cta_group::1`) | source_anchor | error: two `.cta_group` values in one kernel |
| unguarded `prob` load (the original) | source_cluster_cta2_4x1 | error: out-of-bounds load |

## GPU correctness and performance

<!-- gpu -->
Not run: CUDA could not initialize on the local machine (GPU 2 at `0000:52:00.0` reports Unknown Error, which fails
`cuInit` for every process). The GPU test (`tests/examples/test_cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant.py`:
all 41 `CONFIGS` and the 4096³ `BENCH_CONFIGS`, C, D and AMAX byte for byte against the original) and the paired
timing are pending.
<!-- /gpu -->

## Checker cost model

the cost model (docs/development/porting.md §3.6). `source_anchor` mode (fp4, t256x256, 2x1 clusters of CTA pairs) at M = N = K, one
batch, 16 workers; the floor runs the port with its markers erased.

| Size | Floor | Checker | Count-only | Terms (CPU s) | `P_eff` | Checker / floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.25 s | 0.29 s | 0.20 s | 1.6 | 16.9 | 1.16 |
| 2048 | 1.31 s | 1.30 s | 0.75 s | 8.9 | 16.3 | 0.99 |
| 4096 | 4.11 s | 6.11 s | 2.74 s | 47.6 | 14.1 | 1.49 |

- **Growth.** Size exponents from 1024 to 4096: floor 2.02, checker 2.20, count-only 1.90. Terms over 5% at 4096:
  `intra_async` 23% (`alpha` 2.66, `beta` -0.22), `fragments` 20% (2.77 / -0.06), `ledger` 20% (2.31 / 0.07),
  `intra_sync` 8%, `intra_access` 7%, `dispatch` 7% (2.13 / 0.31), `intra_give` 6%. No term's `beta` is above 0.31.
- **Composition.** `P_eff` 14 to 17 (74 pairs on 16 workers); the count-only run is 0.57 to 0.79 of the floor.
- **Prediction.** `c_e` at 2048 times `n_e` at 4096 gives 51.0 CPU s against 47.6 measured (+7%).
