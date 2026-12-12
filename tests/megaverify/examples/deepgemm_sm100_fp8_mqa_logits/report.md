# Report: DeepGEMM SM100 FP8 MQA logits migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
deepgemm_sm100_fp8_mqa_logits --stages verify checkers faults --timeout 2400 --workers 8 --jobs 4` and `--stages cost
--timeout 3000 --workers 16` (`.scratch/migration-results/deepgemm_sm100_fp8_mqa_logits/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the TMEM fences (plan.md) on the six small frontiers | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. Every launch has programmatic stream serialization: MK reports its warning that it checks the kernel alone
(TIRx-harness tools/docs/megaverify/checker-design.md §3.17).

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| q2_kv256 | clean 3.9 s | clean | clean |
| q8_ring_wrap (four query blocks, three Q stages) | clean 3.9 s | clean | clean |
| kv1536_ring_wrap (six KV blocks, five KV stages) | clean 3.9 s | clean | clean |
| h32_d64_bf16 | clean 4.1 s | clean | clean |
| d128_compressed | clean 4.0 s | clean | clean |
| empty_rows | clean 3.6 s | clean | clean |
| large_q64_kv4096_d128_sm8 (32 query blocks on 8 SMs, 16 KV blocks each) | clean 7.5 s | clean | clean |

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no `tcgen05.fence::before_thread_sync` before the math threads' `tmem_empty` arrive | kv1536_ring_wrap | error |
| no `fence.proxy.async` after the scale reads, before `kv_empty` | kv1536_ring_wrap | error |
| the query block's logits rows declared one row short | q8_ring_wrap | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time (8 queries on 2 SMs, head dim 128).

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 1024 keys | 0.28 s | 0.59 s | 0.37 s | 2.1 |
| 2048 keys | 0.45 s | 0.82 s | 0.59 s | 1.8 |
| 4096 keys | 0.74 s | 1.53 s | 1.05 s | 2.1 |

Exponents: MK 0.46 and 0.90, floor 0.66 and 0.71. Every term's call count doubles (alpha 0.98-1.00) except the
per-query access terms, at a cost per call within -0.3 to +0.4.

## GPU

Correctness (B200, local): every `CONFIGS` case matches the original byte for byte.
Performance (KCoral; the source has no benchmark list, its 4096-query, 8192-key test shapes are the benchmark cases):
every case is within 0.999-1.006 of the original.
