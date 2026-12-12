# Report: FlashInfer MXFP8 quantization migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_mxfp8_quantize --stages verify checkers faults` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_mxfp8_quantize/`). The local
GPUs could not initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on six structural cases (linear 4T and 2T, persistent, 128x4 multi-row, column loop, 8x4) | pass |
| marker erasure differs from the original on `bf16_128x4_pad_columns` | pass (the repair below) |

## Defect of the original

In the swizzled small-K path a CTA takes `rows_per_block = (threads / tps) // nsb` rows per batch, and its
thread `tx` serves row `tx // (nsb * tps)` of the batch. When the thread count is not a multiple of a row's
threads, the extra threads compute `row_in_block == rows_per_block`: the first row of the next batch, which that
batch's own threads also quantize. Two threads then store the same output and scale bytes with no order, a data
race (PTX ISA 9.3 §8.7.1), though of equal values. `_compute_optimal_warps` returns 16 warps whenever the row's
warp multiple exceeds 32, so for `k = 1056` (33 blocks, 4 threads each) 116 of 512 threads do this. FlashInfer's
`MXFP8QuantizeSwizzledKernel` (f2e04400, `quantization/kernels/mxfp8_quantize.py:590-727`) has the same mapping.
Upstream Racecheck reports it on the original (`bf16_128x4_pad_columns`: unordered write/write on a scale byte
between warps 46 and 50). The repair skips the batch for those threads (`row_in_block < rows_per_block`), only in
the configurations that have them; every other configuration is unchanged.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| fp16_linear_one_block | clean 3.2 s | error (shuffle) | error (shuffle) |
| bf16_linear_odd | clean 3.3 s | error (shuffle) | error (shuffle) |
| fp16_linear_persistent | clean 3.3 s | clean | clean |
| fp16_linear_two_threads | clean 5.1 s | clean | clean |
| fp16_128x4_pad_rows | clean 3.7 s | clean | clean |
| bf16_128x4_pad_columns | clean 3.5 s | Racecheck error (the defect); Synccheck error (shuffle) | error (shuffle) |
| fp16_128x4_column_loop | clean 3.5 s | clean | clean |
| fp16_128x4_two_threads_column_loop | clean 5.0 s | error (shuffle) | error (shuffle) |
| fp16_128x4_persistent | clean 3.4 s | clean | clean |
| bf16_8x4_pad_rows | clean 3.3 s | clean | clean |
| large_fp16_linear_m1024_k2048 | clean 4.6 s | clean | clean |
| large_fp16_128x4_m1024_k2048 | clean 4.8 s | clean | clean |

"Shuffle": the upstream engine stops at a `shfl.sync` whose full member mask names lanes that already left the
grid-stride loop. PTX waits only for the non-exited member threads and every lane reads an executing lane (the
butterfly stays within a block's threads), so MK accepts it (checker-design §4).

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the repair removed (the original's extra threads) | bf16_128x4_pad_columns | error: a scale byte other threads returned is taken again |
| a linear block's bytes returned before its scale store | bf16_linear_odd | error: the scale store has no permission |
| a swizzled block's bytes returned before its scale store | fp16_128x4_pad_rows | error: the scale store has no permission |

## Checker cost

`COST_CASES`: float16, linear layout, 148 SMs; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| m 128, k 2048 | 0.13 s | 0.80 s | 0.09 s | 6.4 |
| m 512, k 2048 | 0.41 s | 2.98 s | 0.33 s | 7.3 |
| m 2048, k 2048 | 1.32 s | 6.48 s | 0.92 s | 4.9 |
| m 128, k 1024 | 0.11 s | 0.40 s | 0.09 s | 3.6 |
| m 128, k 4096 | 0.21 s | 1.53 s | 0.17 s | 7.2 |
| m 128, k 16384 | 0.60 s | 3.18 s | 0.49 s | 5.3 |

Exponents: rows, MK 0.95 then 0.56; hidden size, 0.96 then 0.53. The second steps cross the source's dispatch
threshold (65536 blocks): two threads per block instead of four, so half the tasks. Every term grows with alpha
about 1 and beta at most 0.06. As for the NVFP4 ports, the ledger (sharded by allocation) dominates at 16 workers
on these one-allocation workloads (open).

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_mxfp8_quantize.py`: every non-PDL `CONFIGS` entry and every `BENCH_CONFIGS`
entry, exact equality of the FP8 output and the scale bytes) is pending.
<!-- /gpu -->
