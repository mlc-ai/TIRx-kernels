# Report: FlashInfer clustered exact top-k migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
flashinfer_fast_topk_clusters --stages verify checkers faults --timeout 2400 --workers 8 --jobs 4` and `--stages cost
--timeout 3000 --workers 16` (`.scratch/migration-results/flashinfer_fast_topk_clusters/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original, except the round barrier of plan.md on the three single-CTA frontiers with four rounds | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| f16_plain_nc1 (one CTA a row, two rounds) | clean 5.7 s | clean | clean |
| f32_plain_nc8 (eight-CTA cluster) | clean 7.5 s | clean | clean |
| f32_all_equal_spill_nc1 (the candidate cache spills to the overflow ring) | clean 6.7 s | Racecheck error, Synccheck review | clean |
| f32_tie_heavy_nc8 (ties across the cluster) | clean 3.8 s | clean | clean |
| bf16_page_table_rowvar | clean 5.3 s | clean | clean |
| f32_ragged_neg | clean 5.7 s | Racecheck error, Synccheck review | clean |
| f32_plain_i64_trivial | clean 5.7 s | clean | clean |
| large_f32_b16_l16384_k256 (16 rows of 16384 in eight-CTA clusters, 128 CTAs) | clean 8.8 s | clean | clean |

Upstream's error on the original is plan.md's round-reset race in single-CTA rows with four rounds; its review is
shared reads of never-written bytes there. MK times are wall times with four frontiers checked at once.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| a thread's own CTA buffers without their permissions | f16_plain_nc1 | error |
| the peers add into rank 0's cursor without the cluster barrier before it | f32_plain_nc8 | error |
| no closing cluster barrier after the cursor exchange (rank 0 may exit during a peer's DSMEM atomic) | f32_plain_nc8 | error |
| single-CTA rows without the round barrier (the original) | f32_all_equal_spill_nc1 | error |
| the overflow ring declared without its first word | f32_all_equal_spill_nc1 | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time (one row in an eight-CTA cluster, k 256).

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 16384 elements | 0.35 s | 0.90 s | 0.45 s | 2.6 |
| 32768 elements | 0.38 s | 1.08 s | 0.46 s | 2.8 |
| 65536 elements | 0.43 s | 1.36 s | 0.49 s | 3.2 |

Exponents: MK 0.26 and 0.33, floor 0.12 and 0.17. MK's synchronization term is 53-65 ms of 24512 synchronizations
over the cluster's 8192 threads. Before the shared-base resume of the instance clocks (2026-11-17) it was 2.6 s, a
constant 8192 x 8192 merge per barrier generation.

## GPU

Correctness (B200, local): every `CONFIGS` case matches the original byte for byte (34 cases).
Performance (KCoral, `BENCH_CONFIGS`, 34 cases): within 0.998-1.012 of the original.
