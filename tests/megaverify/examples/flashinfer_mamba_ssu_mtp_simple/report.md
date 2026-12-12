# Report: FlashInfer selective-state-update MTP simple migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
flashinfer_mamba_ssu_mtp_simple --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_mamba_ssu_mtp_simple/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on six structural cases (bf16, f32 four passes, int16 intermediate, 2-D destinations, two and four CTAs per head) | pass |

The program adds no instruction but the `rbits` mask of the Philox specializations (plan.md).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| bf16_two_tokens | clean 2.9 s | clean | clean |
| f32_passes | clean 6.4 s | clean | clean |
| int16_intermediate | clean 6.7 s | clean | clean |
| rank2_dest | clean 2.9 s | clean | clean |
| varlen_empty | clean 6.8 s | clean | clean |
| varlen_variable | clean 6.9 s | clean | clean |
| padded | clean 6.1 s | clean | clean |
| philox10 | clean 2.9 s | error: `cvt.rs.f16x2 requires zero reserved rbits` (the defect) | clean |
| two_ctas_grouped | clean 8.4 s | clean | clean |
| four_ctas_int16_dest | clean 3.1 s | clean | clean |
| large_b64_h64_d64_s128_t4 | clean 43.4 s | Racecheck over the 1200 s limit; Synccheck clean | Racecheck over the limit; Synccheck clean |

The large frontier is the original's base benchmark shape (64 sequences x 64 heads x 2 CTAs, 8192 CTAs).

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no CTA barrier after the staging's cp.async wait | two_ctas_grouped | error |
| no CTA barrier before the output loop | two_ctas_grouped | error |

## Checker cost

`COST_CASES`: 16 heads, dim 64, dstate 128, 4 tokens, 2 CTAs per head; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| batch 4 (128 CTAs) | 0.36 s | 0.49 s | 0.32 s | 1.4 |
| batch 8 | 0.68 s | 0.97 s | 0.68 s | 1.4 |
| batch 16 | 1.52 s | 1.89 s | 1.44 s | 1.2 |

Exponents: MK 0.99 and 0.96, floor 0.93 and 1.15, count-only 1.07 and 1.08. Two terms grow per call
(`generation` beta 0.58 and 0.42, `ledger` 0.58 then 0): 8 ms and 41 ms of 11.7 s at batch 16, a few tens of
milliseconds extrapolated to the large frontier.

## GPU

Correctness (B200, local): the sampled `CONFIGS` and `BENCH_CONFIGS` cases match the original byte for byte.
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.999-1.001 of the original (batch 1 to 2048, bf16 and
f32 state, intermediate states, z, int16, 1 to 8 tokens).
