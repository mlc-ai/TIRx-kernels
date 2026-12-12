# Report: DeepGEMM SM100 FP8 paged MQA logits migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
deepgemm_sm100_fp8_paged_mqa_logits --stages verify checkers faults --timeout 2400 --workers 8 --jobs 4` and `--stages
cost --timeout 3000 --workers 16` (`.scratch/migration-results/deepgemm_sm100_fp8_paged_mqa_logits/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the changes of plan.md on the seven small frontiers | pass |

The generated CUDA differs from the original's by five statements: three `fence.proxy.async.shared::cta` (the Q
loader and both KV loaders) and two `__syncwarp()`.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. Every launch has programmatic stream serialization: MK reports its warning that it checks the kernel alone
(TIRx-harness tools/docs/megaverify/checker-design.md §3.17).

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| b1_split1 | clean 9.6 s | clean | clean |
| b4_q_ring_wrap (four one-token queries, three Q stages) | clean 9.7 s | Racecheck error | clean |
| pages16_kv_ring_wrap (1000 keys, the KV ring wraps) | clean 9.4 s | Racecheck error | clean |
| next3_h32_d64_bf16 (three-token queries, 32 heads) | clean 10.9 s | Racecheck error | clean |
| varlen_pairs_d128 | clean 15.8 s | clean | clean |
| sm2_split_query (two CTAs share the second query's splits) | clean 3.5 s | clean | clean |
| one_page (40 keys) | clean 3.5 s | clean | clean |
| large_b8_next2_sm8 (8 two-token queries of 2048 keys on 8 SMs) | clean 3.9 s | Racecheck error | clean |

Upstream's error on the original is plan.md's change 3: "no generic->async proxy bridge" between a math thread's
read of a KV scale and the loader's TMA write of the same bytes. MK times are wall times with four frontiers checked
at once.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no `tcgen05.fence::before_thread_sync` before the `accum_empty` arrive | pages16_kv_ring_wrap | error |
| no `__syncwarp()` between the lanes' fences and lane 0's `accum_empty` arrive | b4_q_ring_wrap | error |
| no `__syncwarp()` between the lanes' scale reads and lane 0's `kv_empty` arrive | b1_split1 | error |
| no `fence.proxy.async` before the KV loader's TMA overwrite | pages16_kv_ring_wrap | error |
| no `fence.proxy.async` before the Q loader's TMA overwrite | b4_q_ring_wrap | error |
| a warp's logits columns declared one column short | b1_split1 | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time (two one-token queries on 2 SMs, head dim 128).

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 1024 keys | 0.15 s | 0.24 s | 0.17 s | 1.6 |
| 2048 keys | 0.20 s | 0.32 s | 0.24 s | 1.6 |
| 4096 keys | 0.33 s | 0.54 s | 0.39 s | 1.7 |

Exponents: MK 0.44 and 0.77, floor 0.43 and 0.70.

## GPU

Correctness (B200, local): every `CONFIGS` case matches the original byte for byte (129 cases).

Performance (KCoral, `SGLANG_BENCH_CONFIGS`, 80 cases): geometric mean 0.987.

| next_n | Heads | Cases | Geometric mean | Range |
|---:|---:|---:|---:|---|
| 1 | 32 | 25 | 1.007 | 0.991-1.025 |
| 1 | 64 | 25 | 1.005 | 0.982-1.029 |
| 2 | 32 | 5 | 0.995 | 0.978-1.011 |
| 2 | 64 | 5 | 0.999 | 0.992-1.007 |
| 4 | 32 | 5 | 0.892 | 0.791-0.952 |
| 4 | 64 | 5 | 0.985 | 0.853-1.087 |
| 6 | 32 | 5 | 0.863 | 0.783-0.970 |
| 6 | 64 | 5 | 1.025 | 0.945-1.093 |

Five cases at next_n 4 and 6 with 64 heads are 1.057-1.093; accepted (2026-11-17) as the cost of the PTX
requirements of plan.md. Later KCoral runs of the same program put them at 1.059-1.102 (2026-11-18; accepted
2026-11-19): run-to-run spread of these layout-sensitive cases.
- The two `__syncwarp()` emit no SASS instruction.
- Each `fence.proxy.async.shared::cta` compiles to `MEMBAR.ALL.CTA` and `FENCE.VIEW.ASYNC.S` in the loader. The
  loader's elected TMA issue then becomes a branch instead of predicated instructions.
- These cases are sensitive to code layout. On b16_n4_mp1280_h64 (local B200), a variant whose SASS differs from the
  port's by one `NOP` position runs 3.5% faster, while two builds of the port agree to 0.3%. Without the two
  `fence.proxy.async` it is 1.044; without any change, 0.997.
- Other placements of the fences (on the reading threads, warp-wide before the election) improved some of these cases
  and slowed others by similar amounts.
