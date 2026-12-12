# Report: DeepGEMM SM100 FP4 MQA logits migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
deepgemm_sm100_fp4_mqa_logits --stages verify checkers faults --timeout 2400 --workers 8 --jobs 4` and `--stages cost
--timeout 3000 --workers 16` (`.scratch/migration-results/deepgemm_sm100_fp4_mqa_logits/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the changes of plan.md on the six small frontiers | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| q2_kv256 | clean 11.2 s | clean | clean |
| q8_ring_wrap (four query blocks, three Q stages) | clean 4.6 s | clean | clean |
| kv3072_ring_wrap (twelve KV blocks, ten KV stages) | clean 12.5 s | clean | clean |
| bf16 | clean 11.8 s | clean | clean |
| compressed | clean 20.3 s | clean | clean |
| empty_rows (query blocks without KV blocks) | clean 4.2 s | Racecheck error (plan.md change 2) | clean |
| large_q64_kv4096_sm8 (32 query blocks on 8 SMs, 16 KV blocks each) | clean 13.9 s | clean | clean |

MK times are wall times with four frontiers checked at once.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no `tcgen05.fence::before_thread_sync` before the math threads' `tmem_empty` arrive | kv3072_ring_wrap | error |
| no `fence.proxy.async` between the KV-scale transpose and its `tcgen05.cp` | kv3072_ring_wrap | error |
| the Q-scale `tcgen05.cp` issued for a query block without KV blocks | empty_rows | error |
| the query block's logits rows declared one row short | q8_ring_wrap | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time (8 queries on 2 SMs, head dim 128).

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 1024 keys | 0.22 s | 0.40 s | 0.24 s | 1.8 |
| 2048 keys | 0.34 s | 0.60 s | 0.37 s | 1.7 |
| 4096 keys | 0.52 s | 0.90 s | 0.62 s | 1.7 |

Exponents: MK 0.57 and 0.59, floor 0.65 and 0.60.

## GPU

Correctness (B200, local): every `CONFIGS` case matches the original byte for byte (32 cases).
Performance (KCoral; the source has no benchmark list, its 4096-query, 8192-key test shapes are the benchmark cases):
dense logits 1.016-1.023 of the original, compressed logits 0.928-0.936 (plan.md change 3).
