# Report: FlashInfer stable top-k value sort migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_stable_sort_topk_by_value --stages verify checkers
faults --timeout 1800 --workers 8 --jobs 10` and `--stages cost --timeout 1800 --workers 16`
(`.scratch/migration-results/flashinfer_stable_sort_topk_by_value/`). The local GPUs could not initialize CUDA, so
every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on seven structural cases (every rung at 2 rows, the three dtypes) | pass |

The program adds no instruction.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| f32_r2_k2 | clean 4.6 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f32_r2_k128 | clean 4.6 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f32_r2_k300 | clean 4.7 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f32_r2_k576 | clean 4.7 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f32_r2_k2048 | clean 5.0 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f16_r2_k256 | clean 4.8 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| bf16_r2_k1024 | clean 4.8 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f32_r3_k256_tie_heavy | clean 4.8 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f16_r3_k256_all_equal | clean 4.8 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f32_r3_k512_neg | clean 4.9 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| f32_r3_k256_padded | clean 3.2 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| large_f32_r64_k2048 | clean 7.0 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| large_f16_r64_k512 | clean 5.0 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| large_f32_r256_k256 | clean 4.0 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |

Racecheck's "review": the sort's shared union (rank grid, key and value exchange) is read through one view after
a write through another ("stale-name read through pool alias"); MK tracks the bytes, not the names.

## Soundness controls

The sort's CTA barriers are in the shared block-radix-sort helper, outside `program.py`; the controls check the
task's declarations.

| Injected change | Frontier | MK |
|---|---|---|
| the value row taken read-only | f32_r2_k300 | error: the writeback of a value has no write permission |
| the block-scan storage not taken | f32_r2_k300 | error: a scan store has no permission |

## Checker cost

`COST_CASES`: float32, k 512 (256 threads x 2 items); 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 16 rows | 0.10 s | 0.14 s | 0.09 s | 1.4 |
| 64 rows | 0.13 s | 0.32 s | 0.14 s | 2.5 |
| 256 rows | 0.34 s | 0.97 s | 0.28 s | 2.8 |

Exponents: MK 0.58 and 0.81, below 1: fixed costs still dominate these sub-second runs; every term has alpha 1.00.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_stable_sort_topk_by_value.py`: every `CONFIGS` entry against the original)
is pending.
<!-- /gpu -->
