# Report: FlashInfer selective-state-update MTP vertical migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
flashinfer_mamba_ssu_mtp_vertical --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_mamba_ssu_mtp_vertical/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on seven structural cases (every small frontier but Philox) | pass |

The program adds no instruction but the `rbits` mask of the Philox specializations (plan.md).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. "review": upstream NumSim reports register reads of uninitialized local-array elements, 16 per update thread
of a non-padding slot when the state is updated (and with intermediate states); MK checks shared and global memory.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| bf16_two_tokens | clean 3.1 s | review | review |
| f32_dim128_s128 | clean 3.2 s | review | review |
| dstate96_grouped | clean 3.1 s | review | review |
| partial_chunk | clean 3.1 s | review | review |
| intermediate | clean 3.1 s | review | review |
| no_update | clean 3.1 s | clean | clean |
| padded | clean 3.1 s | review | review |
| philox10 | clean 3.2 s | error: `cvt.rs.f16x2 requires zero reserved rbits` (the defect) | clean |
| large_b64_h64_d64_s128_t4 | clean 32.9 s | review (Racecheck 155 s, Synccheck 120 s) | review |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no update-thread wait on `full` | bf16_two_tokens | error |
| no epilogue wait on `out` | bf16_two_tokens | error |

## Checker cost

`COST_CASES`: 12 heads (4 CTAs a sequence), dim 64, dstate 128, 4 tokens; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| batch 4 (16 CTAs) | 0.50 s | 0.35 s | 0.24 s | 0.7 |
| batch 8 | 0.92 s | 0.57 s | 0.44 s | 0.6 |
| batch 16 | 1.82 s | 1.15 s | 0.95 s | 0.6 |

Exponents: MK 0.69 and 1.02, floor 0.89 and 0.98, count-only 0.89 and 1.12.

## GPU

Correctness (B200, local): the sampled `CONFIGS` and `BENCH_CONFIGS` cases match the original byte for byte.
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.999-1.002 of the original except Philox, 1.010 (the
`rbits` mask).
