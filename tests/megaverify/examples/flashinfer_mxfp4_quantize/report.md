# Report: FlashInfer MXFP4 quantization migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_mxfp4_quantize --stages verify checkers faults` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_mxfp4_quantize/`). The local
GPUs could not initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on all 16 small cases (every reachable body, 1T and 4T) | pass |

The program adds no instruction.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| fp16_linear_one_block | clean 3.0 s | clean | clean |
| bf16_linear_odd | clean 3.1 s | clean | clean |
| fp16_linear_persistent | clean 3.3 s | clean | clean |
| fp16_128x4_pad_rows | clean 3.2 s | clean | clean |
| bf16_128x4_pad_columns | clean 3.3 s | clean | clean |
| fp16_128x4_column_loop | clean 3.8 s | clean | clean |
| fp16_128x4_persistent | clean 3.3 s | clean | clean |
| bf16_8x4_pad_rows | clean 3.1 s | clean | clean |
| fp16_linear_4t_loop | clean 3.2 s | error (shuffle) | error (shuffle) |
| fp16_linear_4t_one_batch | clean 3.2 s | clean | clean |
| fp16_linear_4t_two_in_flight | clean 3.3 s | clean | clean |
| fp16_linear_4t_unrolled | clean 6.5 s | clean | clean |
| fp16_128x4_4t_rows | clean 3.4 s | error (shuffle) | error (shuffle) |
| fp16_128x4_4t_one_batch | clean 3.4 s | clean | clean |
| fp16_128x4_4t_two_rows_in_flight | clean 4.6 s | clean | clean |
| bf16_128x4_4t_column_loop | clean 3.7 s | error (shuffle) | error (shuffle) |
| large_fp16_linear_m1024_k2048 | clean 4.7 s | clean | clean |
| large_fp16_128x4_m1024_k2048 | clean 4.9 s | clean | clean |

The `4t` frontiers set at most 80 SMs (`sms`), where the source dispatches four threads per block; they reach the
one-batch, two-in-flight, unrolled, multi-row, two-rows-in-flight and column-loop bodies. "Shuffle": the upstream
engine stops at a `shfl.sync` whose full member mask names lanes that already left the loop; PTX waits only for
the non-exited member threads and the butterfly reads within a block's four threads, so MK accepts it
(checker-design §4). `small_body_static` is unreachable (its condition equals the two-rows-in-flight one,
dispatched first).

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| a linear 1T block returned before its scale store | bf16_linear_odd | error: the scale store has no permission |
| a swizzled 4T pair of blocks returned before the first scale store | fp16_128x4_4t_two_rows_in_flight | error: the scale store has no permission |

## Checker cost

`COST_CASES`: float16, linear layout, 148 SMs (1T); 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| m 128, k 2048 | 0.12 s | 0.25 s | 0.09 s | 2.2 |
| m 512, k 2048 | 0.25 s | 0.82 s | 0.14 s | 3.2 |
| m 2048, k 2048 | 0.96 s | 2.90 s | 0.61 s | 3.0 |
| m 128, k 1024 | 0.11 s | 0.12 s | 0.09 s | 1.1 |
| m 128, k 4096 | 0.16 s | 0.41 s | 0.12 s | 2.6 |
| m 128, k 16384 | 0.46 s | 1.53 s | 0.26 s | 3.3 |

Exponents: rows, MK 0.84 and 0.91; hidden size, 0.88 and 0.95. Terms grow with alpha 1.00; the one large beta
(ledger, 2.2 from k 1024 to 4096) is on 0.12 s totals and falls to 0.01 on the next step. As for the other
quantization ports, the ledger (sharded by allocation) dominates at 16 workers (open).

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_mxfp4_quantize.py`: every non-PDL `CONFIGS` entry and every `BENCH_CONFIGS`
entry, exact equality of the packed output and the scale bytes) is pending.
<!-- /gpu -->
