# Report: FlashInfer NVFP4 per-token quantization migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_nvfp4_quantize_per_token --stages verify checkers
faults` and `--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_nvfp4_quantize_per_token/`).
The local GPUs could not initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on five structural cases (linear, 128x4, 8x4; one to five blocks per thread) | pass |

The program adds no instruction.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| fp16_linear_one_block | clean 5.1 s | clean | clean |
| bf16_linear_128_blocks | clean 5.2 s | clean | clean |
| fp16_linear_five_blocks_per_thread | clean 5.4 s | clean | clean |
| fp16_linear_zero_row | clean 5.2 s | clean | clean |
| fp16_128x4_pad_columns | clean 5.3 s | clean | clean |
| bf16_128x4_two_row_tiles | clean 5.5 s | clean | clean |
| fp16_128x4_four_iterations | clean 5.3 s | clean | clean |
| bf16_8x4_pad_rows | clean 5.2 s | clean | clean |
| fp16_8x4_pad_columns | clean 5.3 s | clean | clean |
| large_fp16_linear_m1024_k2048 | clean 10.2 s | clean | clean |
| large_fp16_128x4_m1024_k2048 | clean 10.3 s | clean | clean |

The two `large` frontiers are benchmark shapes of the original (1024 rows of 2048, 1024 CTAs). There is one row
per CTA, so no CTA reuses its shared memory.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no CTA barrier after the warp maxima are stored | bf16_linear_128_blocks | error: unordered read/write on `red_buf` (a warp's store races another warp's load) |
| no CTA barrier before `row_scale` returns to the launch | bf16_linear_128_blocks | error: the joint return does not follow another thread's input read |

## Checker cost

`COST_CASES`: float16, linear layout, 148 SMs; 16 workers, one case at a time. The floor is NumSim of the
marker-erased program; count-only is MK's engine alone.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| m 128, k 2048 | 0.16 s | 0.82 s | 0.15 s | 5.3 |
| m 512, k 2048 | 0.51 s | 3.43 s | 0.50 s | 6.7 |
| m 2048, k 2048 | 2.22 s | 13.05 s | 2.13 s | 5.9 |
| m 128, k 1024 | 0.13 s | 0.46 s | 0.12 s | 3.6 |
| m 128, k 4096 | 0.19 s | 1.49 s | 0.17 s | 7.7 |
| m 128, k 16384 | 0.35 s | 5.64 s | 0.29 s | 16.1 |

Exponents between consecutive sizes: rows, MK 1.03 and 0.96 (floor 0.85 and 1.06); hidden size, MK 0.85 and 0.96
(floor 0.30 and 0.43). Every term grows with alpha about 1 and beta about 0: linear in the scale blocks, one task
each. MK over the floor rises with `k` because the floor of 128 CTAs grows less than the data.

At 16 workers the `ledger` term is 86 to 90% of the timed terms. Every task takes and returns bytes of the same
three allocations, and the ledger is sharded by allocation, so the workers wait on three locks: on
`large_fp16_linear_m1024_k2048` (per-token kernel) MK takes 11.2 s with one worker, the ledger 2.1 s of it, and
5.8 s with 16 workers, the ledger 76 CPU s. 6c83c25d is the same (5.8 s). Open: shard the ledger by address range.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_nvfp4_quantize_per_token.py`: every non-PDL `CONFIGS` entry and every
`BENCH_CONFIGS` entry, exact equality of the packed output, the scale bytes and the per-token scales) is pending.
<!-- /gpu -->
