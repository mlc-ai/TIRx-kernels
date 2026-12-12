# Report: MSA sparse-attention forward split-slot preparation migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
msa_sparse_prepare_fwd_split_atomic --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/msa_sparse_prepare_fwd_split_atomic/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original (one kernel serves every shape) | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| uniform_b2_h2 | clean 2.9 s | clean | clean |
| varlen_b3 | clean 2.9 s | clean | clean |
| long_rows | clean 2.8 s | clean | clean |
| over_topk_invalid | clean 2.9 s | clean | clean |
| large_prefill_b1_k131072_h1 | clean 9.7 s | clean (Racecheck 157 s, Synccheck 6 s) | clean |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the threads read `srow` without the barrier's take | uniform_b2_h2 | error |
| the row's split entries written without their permission | varlen_b3 | error |

## Checker cost

`COST_CASES`: one batch, two kv heads, 512 queries, 64 edges a row, chunks of 16; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 64 rows (34 CTAs) | 0.27 s | 0.40 s | 0.32 s | 1.5 |
| 128 rows | 0.55 s | 0.79 s | 0.71 s | 1.4 |
| 256 rows | 1.31 s | 2.08 s | 1.62 s | 1.6 |

Exponents: MK 0.97 and 1.40, floor 1.04 and 1.25, count-only 1.13 and 1.20. Every term's call count doubles with the
rows and its cost per call stays flat (the largest, `intra_access`, 1.01, 0.94, 0.91 us); the MK ratio follows the
floor.

## GPU

Correctness (B200, local): every `CONFIGS` and `BENCH_CONFIGS` case matches the original's split counts, every
edge's query index, and the multiset of slots (which edge gets which slot is atomic-arrival order).
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.999-1.000 of the original.
