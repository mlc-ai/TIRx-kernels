# Report: FlashInfer NVFP4 quantization migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_nvfp4_quantize --stages verify checkers faults` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/flashinfer_nvfp4_quantize/`). The local
GPUs could not initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on six structural cases (linear, persistent linear, SwiGLU, 128x4 multi-row, 128x4 column loop, 8x4) | pass |

The program adds no instruction.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| fp16_linear_one_block | clean 4.5 s | clean | clean |
| bf16_linear_pad65 | clean 4.6 s | clean | clean |
| fp16_linear_persistent | clean 4.8 s | clean | clean |
| fp16_linear_silu | clean 5.0 s | clean | clean |
| fp16_128x4_pad_rows | clean 4.9 s | clean | clean |
| bf16_128x4_pad_columns | clean 4.9 s | clean | clean |
| fp16_128x4_column_loop | clean 5.6 s | clean | clean |
| fp16_128x4_persistent | clean 5.0 s | clean | clean |
| fp16_128x4_silu | clean 5.2 s | clean | clean |
| bf16_8x4_pad_rows | clean 4.7 s | clean | clean |
| large_fp16_linear_m4096_k4096 | clean 14.8 s | clean | clean |
| large_fp16_128x4_m4096_k4096 | clean 14.6 s | clean | clean |
| large_fp16_linear_m1024_k2048 | clean 6.3 s | clean | clean |
| large_fp16_128x4_m1024_k2048 | clean 6.1 s | clean | clean |

`persistent` frontiers set one SM (`sms`, the count the launch helpers read): four CTAs loop over two (linear)
and four (128x4) batches. The column-loop frontier has 513 scale blocks per row, 516 with padding. The `large`
frontiers are benchmark shapes of the original on 148 SMs.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| a linear block's bytes returned to the launch before its stores | bf16_linear_pad65 | error: the scale byte's store has no permission |
| a swizzled block's bytes returned before its stores | fp16_128x4_pad_rows | error: the scale byte's store has no permission |

The kernel has no synchronization to remove; the controls check that the tasks' permissions cover the stores.

## Checker cost

`COST_CASES`: float16, linear layout, 148 SMs; 16 workers, one case at a time. The floor is NumSim of the
marker-erased program; count-only is MK's engine alone.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| m 128, k 2048 | 0.12 s | 0.38 s | 0.09 s | 3.3 |
| m 512, k 2048 | 0.29 s | 1.35 s | 0.21 s | 4.6 |
| m 2048, k 2048 | 1.18 s | 6.04 s | 0.80 s | 5.1 |
| m 128, k 1024 | 0.11 s | 0.25 s | 0.09 s | 2.3 |
| m 128, k 4096 | 0.17 s | 0.80 s | 0.12 s | 4.8 |
| m 128, k 16384 | 0.60 s | 3.09 s | 0.37 s | 5.2 |

Exponents between consecutive sizes: rows, MK 0.92 and 1.08; hidden size, MK 0.85 and 0.98. Every term grows
with alpha 1.00 and beta at most 0.13: linear in the scale blocks, one task each. MK over the floor rises with the
size because the floor grows less than the data at the small sizes.

At 16 workers the `ledger` term is 86 to 90% of the timed terms. Every task takes and returns bytes of the same
three allocations, and the ledger is sharded by allocation, so the workers wait on three locks: on
`large_fp16_linear_m1024_k2048` (per-token kernel) MK takes 11.2 s with one worker, the ledger 2.1 s of it, and
5.8 s with 16 workers, the ledger 76 CPU s. 6c83c25d is the same (5.8 s). Open: shard the ledger by address range.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_nvfp4_quantize.py`: every non-PDL `CONFIGS` entry and every `BENCH_CONFIGS`
entry, exact equality of the packed output and the scale bytes) is pending.
<!-- /gpu -->
