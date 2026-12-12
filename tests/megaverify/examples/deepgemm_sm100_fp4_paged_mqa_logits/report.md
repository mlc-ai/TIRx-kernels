# Report: DeepGEMM SM100 FP4 paged MQA logits migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
deepgemm_sm100_fp4_paged_mqa_logits --stages verify checkers faults --timeout 2400 --workers 8 --jobs 4` and `--stages
cost --timeout 3000 --workers 16` (`.scratch/migration-results/deepgemm_sm100_fp4_paged_mqa_logits/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the Q loader's proxy fence (plan.md) on the seven small frontiers | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. Every launch has programmatic stream serialization: MK reports its warning that it checks the kernel alone
(TIRx-harness tools/docs/megaverify/checker-design.md §3.17). Upstream asks for review of shared reads of never-written bytes on both kernels: the scale
buffers are padded to 128 elements and the in-place transposes read the padding.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| b1_split1 | clean 12.6 s | review | review |
| b4_q_ring_wrap (four one-token queries, three Q stages) | clean 3.6 s | Racecheck error (plan.md's change) | review |
| pages40_kv_ring_wrap (2500 keys, the KV ring wraps) | clean 3.7 s | review | review |
| next3_h32_bf16 (three-token queries, 32 heads) | clean 14.5 s | Racecheck error (plan.md's change) | review |
| varlen_pairs_d128 | clean 23.9 s | clean | clean |
| sm2_split_query (two CTAs share the second query's splits) | clean 3.6 s | review | review |
| one_page (40 keys) | clean 3.7 s | review | review |
| large_b8_next2_sm8 (8 two-token queries of 2048 keys on 8 SMs) | clean 4.2 s | clean | clean |

MK times are wall times with four frontiers checked at once.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no `tcgen05.fence::before_thread_sync` before the math threads' `tmem_empty` arrive | pages40_kv_ring_wrap | error |
| no `fence.proxy.async` between the KV-scale transpose and its `tcgen05.cp` | pages40_kv_ring_wrap | error |
| no `fence.proxy.async` before the Q loader's TMA overwrite of the weights | b4_q_ring_wrap | error |
| a warp's logits columns declared one column short | b1_split1 | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time (two one-token queries on 2 SMs, head dim 128).

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 1024 keys | 0.13 s | 0.19 s | 0.14 s | 1.5 |
| 2048 keys | 0.18 s | 0.28 s | 0.20 s | 1.5 |
| 4096 keys | 0.28 s | 0.58 s | 0.33 s | 2.1 |

Exponents: MK 0.51 and 1.07, floor 0.50 and 0.66.

## GPU

Correctness (B200, local): every `CONFIGS` case matches the original byte for byte (80 cases).
Performance (KCoral; the source has no benchmark list, its 16-query, 128-page test shapes are the benchmark cases):
every case is within 0.997-1.003 of the original.
