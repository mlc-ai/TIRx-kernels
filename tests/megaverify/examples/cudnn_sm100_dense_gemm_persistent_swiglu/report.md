# Report: persistent dense GEMM with interleaved SwiGLU

The checks of [plan.md](plan.md), run on 2026-11-14 with the standalone-TIRx toolchain pinned in `toolchain.toml`
(tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker (`MK_CHECKER=sep`).
Checker evidence: `python -m mvtools.accept cudnn_sm100_dense_gemm_persistent_swiglu --stages verify checkers faults
--timeout 300 --workers 16 --jobs 12` (`.scratch/migration-results/cudnn_sm100_dense_gemm_persistent_swiglu/`).
The local GPUs could not initialize CUDA (GPU 2 fell off), so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `pair_..._t128x128_c1x1_l1` and `bf16-pair-cluster2x2` | pass (plan.md) |

Generated CUDA of `perf01_m4096_n4096_k4096` (CTA pairs, 16x1 cluster), call sites per instruction (port − original):

| Original | Port | Reason |
|---|---|---|
| A speculative `try_wait.acquire.cta` before each wait loop (4) | the wait loop alone (`mbarrier_wait`, 3) | takes wait with their contract's loop (plan.md) |
| `expect_tx` on the local barrier before the TMA loads | `mapa` of the leader's barrier and `expect_tx` after them | the arming give closes the issuing task |
| C staging slot `(previous_subtiles + subtile / 2) & 1`, `wait_group.read 3` | `((previous_subtiles + subtile) / 2) & 1`, `wait_group.read 1` | change 1 |
| `wait_group.read 0` after the closing barrier | `wait_group 0` before it | change 2 |
| — | +1 `tcgen05.wait::ld`, +1 `__syncwarp` | change 3 |
| `acc_empty`: `arrive.shared::cluster` (`.release.cta`), `try_wait.parity.shared` (`.acquire.cta`) | `fence::before_thread_sync` + `arrive.relaxed.cluster`; `try_wait.relaxed.cluster` / `.acquire.cluster` + 2 `fence::after_thread_sync` | change 4 |
| `tmem_dealloc` handshake at `.cta` | `arrive.relaxed.cluster`, `try_wait.relaxed.cluster` | change 5 |

The `tcgen05.commit` instructions are identical (`cta_group::2` with pairs).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` at the same inputs. All 37 frontiers
are clean under MK (wall time per frontier, 16 workers):

| Frontiers | MK | Racecheck (original) | Synccheck (original) |
|---|---|---|---|
| 20 `pair_m256_n256_k256_*` | clean, 1.0–4.5 s | 13 clean; error on the e4 16-CTA cluster; 4 incomplete; 5 crash | 14 clean; 4 incomplete; 5 crash |
| 5 `tail_*` | clean, 1.1–2.9 s | 4 clean; 1 crash | same |
| `persistent-149-work-on-148-ctas` | clean 1.8 s | error | clean |
| `persistent-297-work-on-148-ctas` | clean 2.3 s | error | clean |
| `persistent-pair-223-work-on-74-pairs` | clean 7.3 s | error | clean |
| `bf16-pair-cluster{2x1,2x2,4x1}` | clean, 1.2 s | clean | clean |
| `large_m1024_*` (bf16 c1x1, f32 c2x1, e4 c16x1) | clean, 2.4 / 2.0 / 6.4 s | clean / incomplete / error | clean / incomplete / clean |
| `large_m2048_*` | clean, 11.1 / 6.9 / 16.2 s | error / incomplete / error | clean / incomplete / clean |

- Racecheck's errors are change 1: a step's `stmatrix` rewrites the C staging slot (numbered by subtile) that the
  previous step's bulk store still reads, with no proxy bridge between them. It shows wherever a CTA runs enough
  epilogue steps to reuse a slot.
- Crash: the upstream TensorMap model has no `float8_e5m2` (every e5m2 frontier).

Upstream Racecheck and Synccheck on the marker-erased program (the code that runs) are clean on all 26 frontiers
they run; the other 11 stop as on the original (6 swizzle enum 4, 5 `float8_e5m2`). The C staging race is gone. Incomplete: its native frontend does
  not support the TensorMap swizzle enum 4 (`128B_ATOM_32B`, the f32/tf32 paths). MK checks both.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| C slot numbered by subtile (the original) | persistent-149 | error: the next step's `stmatrix` unordered with the bulk store's read |
| `wait_group.read 3` (the original) | persistent-297 | error: same, a slot two steps later |
| final `wait_group.read 0` | pair_..._t128x128_c1x1_l1 | error: the output's launch return is not after the bulk store's global write |
| no `tcgen05.wait::ld` | persistent-297 | error: the next MMA's TMEM write unordered with the `tcgen05.ld` |
| no `fence::before_thread_sync` before the `acc_empty` arrival | persistent-297 | error: same |
| CTA-scope `acc_empty` | persistent-pair-223 | error: cross-CTA handoff narrower than cluster scope (M-scope) |
| commit links without `cta_group=2` (`tcgen05.commit.cta_group::1`) | bf16-pair-cluster2x1 | error: two `.cta_group` values in one kernel |

## GPU correctness and performance

<!-- gpu -->
Not run: CUDA could not initialize on the local machine (GPU 2 at `0000:52:00.0` reports Unknown Error, which fails
`cuInit` for every process), and KCoral's `tvm_tirx` 0.1.0rc2 cannot run new examples. The GPU test
(`tests/examples/test_cudnn_sm100_dense_gemm_persistent_swiglu.py`: all 75 `CONFIGS` and the 20 modes at 4096³
byte for byte against the original) and the paired timing are pending. The CUDA differences above are those of the
accepted port, which measured within 2% at 1024³ and within 1% from 4096³.
<!-- /gpu -->

## Checker cost model

the cost model (docs/development/porting.md §3.6): `T = T_engine + sum_e n_e * c_e / P_eff + rest`, with `T_engine` from a count-only run.
The NumSim floor runs the port with its markers erased; 16 workers; M = N = K.

| Mode, size | Floor | Checker | Count-only | Terms (CPU s) / 16 | Checker / floor |
|---|---:|---:|---:|---:|---:|
| bf16 t128x128 c1x1, 1024 | 0.67 s | 1.05 s | 0.63 s | 0.4 s | 1.57 |
| 2048 | 4.2 s | 7.5 s | 5.0 s | 3.1 s | 1.79 |
| 4096 | 30.9 s | 56.8 s | 32.4 s | 22.8 s | 1.84 |
| 8192 | 247 s | 408 s | 253 s | 158 s | 1.65 |
| e4 t256x192 c16x1, 1024 | 1.6 s | 4.6 s | 2.3 s | 1.0 s | 2.98 |
| 2048 | 5.2 s | 14.6 s | 6.7 s | 2.4 s | 2.80 |
| 4096 | 33.4 s | 78.3 s | 43.4 s | 13.8 s | 2.34 |

- **Growth.** Floor, checker and count-only grow alike: size exponents 2.7–3.0 for the 1-CTA mode (work is M·N·K)
  and 1.6–2.7 for the 16-CTA cluster. The ratio does not grow with size.
- **Composition, 1-CTA mode.** Checker minus count-only equals the terms over 16 workers within 15%; the engine is
  55–65% of the time. Top terms at 8192³: `ledger` 729 CPU s, `intra_access` 525, `intra_async` 465, `fragments`
  280. Costs per call are flat (`fragments` 29 us, `intra_async` 48–60 us) except `ledger`, 53 → 105 us from 2048³
  to 8192³: the launch ledger grows with the windows held to launch end (inputs and outputs), the one term with
  `beta` > 0.
- **Composition, 16-CTA clusters.** Checker minus count-only is 2.4–3.4× the terms over 16 workers, without lock
  waits: about 9 clusters fit the machine, and the effective parallelism of the terms is 5–7 (`P_eff`). The count-only
  run is 1.3–1.4× the floor (multicast payload events); `intra_async` costs 150–240 us per call (a multicast payload
  writes 16 CTAs).
