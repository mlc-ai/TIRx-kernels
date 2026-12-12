# Report: cuDNN SM100 blk64 split-attention forward combine migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
cudnn_sm100_bsa_forward_combine_blk64 --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/cudnn_sm100_bsa_forward_combine_blk64/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on every small frontier | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. "review": a partial tile's threads read their out-of-range rows' ring fragments (never loaded) and discard
them; upstream NumSim reports the uninitialized shared reads.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| sq17_s3_tail_tile | clean 2.9 s | review | review |
| b2_h3_sq20_s4 | clean 2.9 s | review | review |
| sq16_s2_all_dead | clean 3.0 s | clean | clean |
| h2_sq16_s9 | clean 2.9 s | clean | clean |
| sq5_s256 | clean 3.4 s | Racecheck incomplete ("analysis incomplete"), Synccheck review | as the original |
| large_h8_sq2048_s8 | clean 24.5 s | clean (Racecheck 64 s, Synccheck 22 s) | clean |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no CTA barrier between the weight normalization and the split loop | b2_h3_sq20_s4 | error |
| the thread's output fragments declared one element short | sq17_s3_tail_tile | error |

## Checker cost

`COST_CASES`: 4 heads, 4 splits; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 256 queries (64 x 2 CTAs) | 0.58 s | 0.58 s | 0.51 s | 1.0 |
| 512 queries | 1.13 s | 1.12 s | 1.06 s | 1.0 |
| 1024 queries | 2.50 s | 2.32 s | 2.20 s | 0.9 |

Exponents: MK 0.94 and 1.05, floor 0.97 and 1.14, count-only 1.06 and 1.06.

## GPU

Correctness (B200, local): every `CONFIGS` and `BENCH_CONFIGS` case matches the original byte for byte.
Performance (KCoral): every `BENCH_CONFIGS` case is within 1.000-1.002 of the original.
