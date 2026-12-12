# Report: FlashInfer selective-state-update MTP horizontal migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
flashinfer_mamba_ssu_mtp_horizontal --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_mamba_ssu_mtp_horizontal/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on six structural cases (bf16, dstate 96 grouped, five tokens, intermediate states, no update, padding) | pass |
| marker erasure differs from the original by the approved proxy fence on the dim-128 case | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| bf16_two_tokens | clean 3.1 s | clean | clean |
| f32_dim128_s128 | clean 3.1 s | Racecheck error: "no generic->async proxy bridge" between an update thread's read of a stage and the TMA's reload (the defect); Synccheck clean | clean |
| dstate96_grouped | clean 3.1 s | clean | clean |
| five_tokens | clean 3.1 s | clean | clean |
| intermediate | clean 3.0 s | clean | clean |
| no_update | clean 3.0 s | clean | clean |
| padded | clean 3.2 s | clean | clean |
| philox10 | clean 3.1 s | error: `cvt.rs.f16x2 requires zero reserved rbits` (the defect) | clean |
| large_b64_h64_d64_s128_t4 | clean 34.5 s | clean (Racecheck 108 s, Synccheck 17 s) | clean |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no update-thread wait on `full` | bf16_two_tokens | error |
| no update-thread wait on `out_ready` | bf16_two_tokens | error |

## Checker cost

`COST_CASES`: 8 heads, dim 64, dstate 128, 4 tokens; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| batch 16 (128 CTAs) | 0.32 s | 0.67 s | 0.37 s | 2.1 |
| batch 32 | 0.62 s | 1.31 s | 0.72 s | 2.1 |
| batch 64 | 1.22 s | 2.61 s | 1.50 s | 2.1 |

Exponents: MK 0.97 and 0.99, floor 0.95 and 0.98, count-only 0.95 and 1.05.

## GPU

Correctness (B200, local): the sampled `CONFIGS` and `BENCH_CONFIGS` cases match the original byte for byte.
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.990-1.001 of the original; dim 128 (the proxy fence)
is 1.000 and Philox (the `rbits` mask) 0.990.
