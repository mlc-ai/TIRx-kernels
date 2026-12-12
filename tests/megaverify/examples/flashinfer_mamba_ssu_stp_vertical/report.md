# Report: FlashInfer selective-state-update STP vertical migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
flashinfer_mamba_ssu_stp_vertical --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_mamba_ssu_stp_vertical/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on three structural cases (bf16 dim 64, float32 dim 128, dstate 96) | pass |
| marker erasure differs from the original by the approved int16 `warp_sync` on two cases (in place, destination indices) | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| bf16_dim64 | clean 3.2 s | clean | clean |
| f32_dim128 | clean 3.6 s | clean | clean |
| dstate96 | clean 3.3 s | clean | clean |
| int16_scales | clean 3.3 s | Racecheck error: the same-warp scale race (plan.md); Synccheck clean | clean |
| int16_dst_indices | clean 3.2 s | Racecheck error, as above; Synccheck clean | clean |
| z_no_bias_no_softplus | clean 3.4 s | clean | clean |
| no_update | clean 3.2 s | clean | clean |
| dst_indices | clean 3.1 s | clean | clean |
| padded | clean 3.3 s | review: a padding row's consumers read the stage's uninitialized shared state and discard the result | review |
| philox10 | clean 3.3 s | clean | clean |
| large_b64_h64_d64_s128 | clean 34.1 s | clean (Racecheck 106 s, Synccheck 18 s) | clean |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no consumer wait on `full` | bf16_dim64 | error |
| no consumer wait on `consumers_ready` | bf16_dim64 | error |

## Checker cost

`COST_CASES`: 16 heads, dim 64, dstate 128; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| batch 8 (128 CTAs) | 0.36 s | 0.65 s | 0.41 s | 1.8 |
| batch 16 | 0.67 s | 1.45 s | 0.70 s | 2.2 |
| batch 32 | 1.31 s | 2.42 s | 1.36 s | 1.8 |

Exponents: MK 1.16 and 0.74, floor 0.87 and 0.98, count-only 0.77 and 0.95; from batch 8 to 32 MK grows 3.7x and
the floor 3.6x.

## GPU

Correctness (B200, local): the sampled `CONFIGS` and `BENCH_CONFIGS` cases match the original byte for byte.
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.998-1.001 of the original; int16 (the added `warp_sync`)
is 0.998.
