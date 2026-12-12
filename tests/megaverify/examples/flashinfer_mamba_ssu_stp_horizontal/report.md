# Report: FlashInfer selective-state-update STP horizontal migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
flashinfer_mamba_ssu_stp_horizontal --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_mamba_ssu_stp_horizontal/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on five structural cases (bf16 dstate 128 and 256, float32, float16 dim 128, dstate 64) | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| bf16_dstate128 | clean 3.3 s | clean | clean |
| bf16_dstate256_steady | clean 3.5 s | clean | clean |
| f32_dstate128_steady | clean 3.3 s | clean | clean |
| f16_dim128 | clean 3.4 s | clean | clean |
| dstate64_two_stages | clean 3.3 s | clean | clean |
| z_no_bias_no_softplus | clean 3.2 s | clean | clean |
| no_update | clean 3.4 s | clean | clean |
| dst_indices | clean 3.4 s | clean | clean |
| padded | clean 3.3 s | review: a padding row's consumers read the stage's uninitialized shared state and discard the result | review |
| philox10 | clean 3.2 s | clean | clean |
| large_b64_h64_d64_s128 | clean 37.7 s | clean (Racecheck 113 s, Synccheck 18 s) | clean |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no consumer wait on `full` | bf16_dstate256_steady | error |
| no consumer wait on `consumers_ready` | bf16_dstate128 | error |

## Checker cost

`COST_CASES`: 16 heads, dim 64, dstate 128; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| batch 8 (128 CTAs) | 0.39 s | 0.82 s | 0.40 s | 2.1 |
| batch 16 | 0.67 s | 1.55 s | 0.76 s | 2.3 |
| batch 32 | 1.31 s | 3.26 s | 1.56 s | 2.5 |

Exponents: MK 0.91 and 1.07, floor 0.77 and 0.98, count-only 0.92 and 1.05. `ledger` grows per call (beta 0.47 and
0.22) only with 16 workers: with one worker its per-call cost is 6.6 us at batch 8 and 7.1 us at batch 32, and every
other term is flat too. The excess is lock contention: every Task takes pieces of the same few global storages
(the seed, the per-head parameters, the state), which share a ledger shard; about 0.2 s of the 3.26 s at batch 32.

## GPU

Correctness (B200, local): the sampled `CONFIGS` and `BENCH_CONFIGS` cases match the original byte for byte.
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.999-1.001 of the original (dim 64 and 128, dstate 64 to
256, bf16, f16 and f32 state, group ratios 1 to 64, z, no update, destination indices, padding, Philox).
