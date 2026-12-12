# Report: MSA sparse-attention forward combine migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
msa_sparse_atten_fwd_combine --stages verify checkers faults --timeout 2400 --workers 8 --jobs 4` and `--stages cost
--timeout 3000 --workers 16` (`.scratch/migration-results/msa_sparse_atten_fwd_combine/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on the five small frontiers | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. Every launch has programmatic stream serialization: MK reports its warning that it checks the kernel alone
(TIRx-harness tools/docs/megaverify/checker-design.md §3.17).

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| fp32_two_batches | clean 3.1 s | review | review |
| fp16_temperature | clean 3.2 s | review | review |
| bf16_output_scale | clean 3.0 s | review | review |
| fp8_seqused | clean 3.0 s | review | review |
| fp32_topk32 | clean 3.7 s | review | review |
| large_qh16_t16 (4915 queries x 16 heads, topk 16) | clean 105.0 s | review (Racecheck 441.5 s, Synccheck 52.4 s) | review |

Upstream asks for review of the staged partial and permutation rows of a partial row tile, which were never loaded
and which their threads read and discard; a frontier with a full tile is clean.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no CTA barrier between the column permutation's writes and its reads | fp32_two_batches | error |
| the output fragments declared one element short | bf16_output_scale | error |
| no `griddepcontrol.wait` (the partials read concurrently with the forward grid) | fp32_two_batches | error |
| the varlen bounds not declared launch-available | fp8_seqused | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 256 queries | 0.34 s | 0.50 s | 0.25 s | 1.5 |
| 512 queries | 0.70 s | 0.87 s | 0.50 s | 1.2 |
| 1024 queries | 1.12 s | 1.52 s | 0.92 s | 1.4 |

Exponents: MK 0.78 and 0.81, floor 1.02 and 0.69. Every term's call count doubles (alpha 0.98-1.00) at a flat cost
per call (beta -0.4 to 0.1).

## GPU

Correctness (B200, local): every `CONFIGS` and `BENCH_CONFIGS` case matches the original byte for byte.
Performance (KCoral): every `BENCH_CONFIGS` case is within 0.998-1.000 of the original.
