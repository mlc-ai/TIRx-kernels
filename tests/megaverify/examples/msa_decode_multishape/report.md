# Report: MSA sparse decode, q16 two-tile route

The checks of [plan.md](plan.md), run on 2026-11-13 with the standalone-TIRx toolchain pinned in `toolchain.toml`
and the separated checker (`MK_CHECKER=sep`). Checker evidence: `python -m mvtools.accept msa_decode_multishape`
(`.scratch/migration-results/msa_decode_multishape/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on `items4_ctas1` and `items3_ctas2_split` | pass (the four changes of plan.md) |

Generated CUDA of the release configuration, call sites per instruction (port − original), all from the four
changes:

| Change | Instructions |
|---|---|
| 1. metadata slot readers | +1 `mbarrier.arrive` (the MMA warp's), `union_free` counts 288 |
| 2. score loads complete | +3 `tcgen05.wait::ld` (one per unrolled softmax step) |
| 3. Tensor Memory fences | +10 `tcgen05.fence::before_thread_sync`, +17 `tcgen05.fence::after_thread_sync` |
| 4. split merge | `fence.acq_rel` + `st.relaxed` → `red.release.gpu.add`; 128-thread `ld.acquire` poll → thread 0's acquire poll; +1 `bar.sync` |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` at the same inputs (16 workers).

| Frontier | MK | Racecheck (original) | Synccheck (original) |
|---|---|---|---|
| items4_ctas1 | clean 3.8 s | error: metadata slot race | clean |
| items3_ctas2_split | clean 3.5 s | error: metadata slot race | error: merge deadlock |
| items3_ctas2_masked | clean 3.4 s | error: metadata slot race | error: merge deadlock |
| items16_ctas6 | clean 4.4 s | error: metadata slot race | error: merge deadlock |

The upstream errors are the original's defects that changes 1 and 4 repair:

- Racecheck: the MMA warp (warp 8) reads `union_meta[slot * 8]` and the loader (warp 9) rewrites it two items
  later with no synchronization between them (`union_free` counts only the softmax threads). This is case 1 of
  the paper.
- Synccheck: half 1's warps poll the merge flag while thread 0, after its own merge, resets it; a warp that has
  not yet seen the flag spins forever.

Racecheck also lists 28–32 `tmem_lifetime_review` entries (status review): TMEM loads followed by a conflicting
write with only a register dependency between them. Change 2 completes the score loads with `tcgen05.wait::ld`
before the MMA warp reuses them; the 8 entries left on the marker-erased program are the in-place O rescale, a
`tcgen05.ld` and a `tcgen05.st` to the same columns by one warp, which PTX's pipeline table orders (ld -> st,
9.7.18.6.2) and upstream's table of five pairings does not name.

Upstream Racecheck and Synccheck on the marker-erased program: Synccheck clean on all four frontiers, Racecheck
review (those 8 entries) on all four.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the original slot release: `union_free.init(256)`, no MMA arrival | items4_ctas1 | error: the loader's W take of the slot misses the R share the MMA warp of item 0 holds |
| no `tcgen05.wait::ld` before the score release | items4_ctas1 | error: the next QK's write of S unordered with the score loads |
| no `before_thread_sync` before the score release | items4_ctas1 | error: same |
| no `before_thread_sync` before the P tail release | items4_ctas1 | error: PV's read of P unordered with its stores |
| no `before_thread_sync` before the O release | items4_ctas1 | error: the next item's PV write of O unordered with the epilogue loads |
| half 1 without the Counter acquire | items3_ctas2_split | error: the relay gives a partial the Tile does not hold |

## GPU correctness

<!-- gpu -->
`tests/examples/test_msa_decode_multishape.py` ran on local B200 GPU 6 (CUDA 13.4): 3 passed. The cases are
the release configuration `mtp_bf16_b128_q16_kv4096_h64` (seed 50) and seeds 51 and 52; each runs the port twice on
fresh outputs and compares it byte for byte with the original. The port's output also passes the original's own
FP32 oracle gate (`check_correctness`, outputs prefilled with NaN and 42) on all three, max abs error 2.4e-4.
KCoral could not run new examples: its `tvm_tirx` 0.1.0rc2 lacks `Target.current`, which the pinned
`tirx_kernels.runner` calls (`examples/gemm` fails the same way).
<!-- /gpu -->

## Performance

`tests/tools/bench_local.py`, local B200 GPU 6, kernel time over 10 rounds of 50 calls, both buffer sets:

| Configuration | Port | Original | Port / original | Original / itself |
|---|---:|---:|---:|---:|
| mtp_bf16_b128_q16_kv4096_h64 (run 1) | 196.95 us | 195.74 us | 1.006 | 1.001 |
| mtp_bf16_b128_q16_kv4096_h64 (run 2) | 196.32 us | 195.21 us | 1.006 | 1.002 |

The port is 0.6% slower, within the 1% bound.

## Checker cost model

the cost model (docs/development/porting.md §3.6): `T = T_engine + sum_e n_e * c_e / P_eff + rest`, with `T_engine` from a count-only
run. Inputs: every token selects blocks 0–15 of its request (`checker_inputs`). The NumSim floor runs the port with
its markers erased: the original spins forever in its merge (change 4) at 256 items, 108 of them split.

| Size (16 workers) | Floor | Checker | Count-only | Terms (CPU s) / 16 | Checker / floor |
|---|---:|---:|---:|---:|---:|
| 128 items × 32 blocks, 128 CTAs | 18.6 s | 19.2 s | 16.7 s | 2.8 s | 1.03 |
| 256 items × 32 blocks, 148 CTAs | 35.3 s | 42.1 s | 34.7 s | 6.9 s | 1.19 |
| 512 items × 8 blocks, 148 CTAs | 23.6 s | 27.6 s | 22.1 s | 4.5 s | 1.17 |
| 512 items × 16 blocks, 148 CTAs | 43.0 s | 50.6 s | 45.7 s | 7.6 s | 1.18 |
| 512 items × 32 blocks, 148 CTAs (release shape) | 65.3 s | 76.5 s | 64.7 s | 12.2 s | 1.17 |

- **Composition.** Checker minus count-only equals the terms over 16 workers within 0.5 s, except 512 × 16 blocks
  (4.8 s against 7.6 s); the engine is 85% of the time. No call over one second (no serial step).
- **Growth.** Over items (128 → 512) every term has `alpha` 0.98–1.00 and `beta` 0.00–0.07: the time is linear
  in items (exponent 1.00). Over blocks the time grows as 0.74, as the floor does: blocks 16–31 are selected by no
  token, so their softmax steps are idle.
- **Costs per call.** `intra_give` 17 us, `intra_async` 10 us, `fragments` 9 us, `occurrence` 4 us,
  `intra_access` 0.6 us at the release shape. A give touches one warp's 32 Tensor Memory lanes and few history
  classes, against 1.5 ms per give in alphamoe (section 3 of the cost model).
- **Prediction.** `c_e` at 128 items times `n_e` at 512 items gives 178 CPU s against 196 measured (−9%). From the
  one-worker 4-item size it gives 134 (−32%): the cost per call rises with 16 workers.

One worker, small sizes: the terms are 12–14% of the checker's time, `rest` within ±6%, `beta` −0.04 to +0.12, and
`c_e` of a size times `n_e` of an 8× larger one predicts the terms within 4–10%.
