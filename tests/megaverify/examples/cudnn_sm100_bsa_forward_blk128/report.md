# Report: cuDNN SM100 blk128 block-sparse attention forward migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
cudnn_sm100_bsa_forward_blk128 --stages verify checkers faults --timeout 2400 --workers 16 --jobs 2` and `--stages
cost --timeout 3000 --workers 16` (`.scratch/migration-results/cudnn_sm100_bsa_forward_blk128/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the changes of plan.md on the small frontiers | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| d128_mha_sq257 | clean 16.5 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| d64_mqa_pack_var_empty | clean 16.4 s | Racecheck error, Synccheck clean | Racecheck error, Synccheck clean |
| d96_fp16_gqa_pack_nomask_nolse | clean 17.3 s | Racecheck error, Synccheck clean | Racecheck error, Synccheck clean |
| d128_mha_sq257_clc_sm2_rescale | clean 5.4 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| large_d128_mqa_sq512_skv8192_kv32_sm16 | clean 94.1 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |

Upstream Racecheck asks for review where a warp stores to the TMEM columns it just loaded (PTX's pipelined
`tcgen05.ld` → `tcgen05.st` pair). On the original it also asks where the MMA and the deallocation reuse columns the
softmax loaded without `tcgen05.wait::ld`; the port waits. With d 64 and 96 it reports the MMA warp's deallocation
after its last MMAs. The correction warps observed their completion (`oacc_full`) and pass it on through `bar.sync 2`,
but upstream does not credit that relay. It reports the same on the original.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the softmax relays the PV's completion to the correction warps without `tcgen05.fence::before_thread_sync` | d128_mha_sq257_clc_sm2_rescale | error |
| the softmax's score load right after `spo_full`, without `tcgen05.fence::after_thread_sync` | d128_mha_sq257 | error |
| the softmax frees the score columns (`spo_empty`) without waiting for its loads of them | d64_mqa_pack_var_empty | error |
| the work item's output box declared one token short | d128_mha_sq257 | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 8 items | 0.56 s | 0.58 s | 0.82 s | 1.0 |
| 16 items | 0.94 s | 0.95 s | 1.08 s | 1.0 |
| 32 items | 1.94 s | 2.01 s | 2.14 s | 1.0 |

Exponents: MK 0.71 and 1.08, floor 0.76 and 1.04.

## GPU

Correctness (B200, local): every `CONFIGS` and `BENCH_CONFIGS` case matches the original byte for byte (56 cases).
Performance (KCoral, all 24 `BENCH_CONFIGS`): every case is at most 1.005 of the original; geomean 0.969.
- d 128: 0.930-0.948.
- d 96: 0.963-1.002 (p19, the case of change 4: 1.002).
- d 64: 0.997-1.005.
