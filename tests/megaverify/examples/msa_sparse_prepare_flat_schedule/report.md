# Report: MSA sparse-attention flat-schedule preparation migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
msa_sparse_prepare_flat_schedule --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/msa_sparse_prepare_flat_schedule/`).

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
| uniform_b2_h2_split | clean 2.9 s | clean | clean |
| varlen_b5_h1 | clean 2.8 s | clean | clean |
| long_rows_b1 | clean 2.8 s | clean | clean |
| sparse_b3_h3 | clean 2.8 s | clean | clean |
| large_prefill_b1_k131072_h1 | clean 4.7 s | clean | clean |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the slot table written without its permission | uniform_b2_h2_split | error |
| lane 0's CSR bounds declared one element short | varlen_b5_h1 | error |

## Checker cost

`COST_CASES`: one batch, two kv heads, chunks of 4; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 256 rows (128 CTAs) | 0.12 s | 0.18 s | 0.09 s | 1.5 |
| 512 rows | 0.17 s | 0.31 s | 0.15 s | 1.9 |
| 1024 rows | 0.32 s | 0.63 s | 0.28 s | 2.0 |

Exponents: MK 0.84 and 1.01, floor 0.51 and 0.94, count-only 0.63 and 0.92; the floor's fixed cost dominates the
small cases. The largest term is the Launcher ledger (three pieces a thread), at a per-call cost that does not grow.

## GPU

Correctness (B200, local): every `CONFIGS` and `BENCH_CONFIGS` case matches the original's work count and its work
rows as a multiset (the slots are atomic-arrival order).
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.999-1.002 of the original.
