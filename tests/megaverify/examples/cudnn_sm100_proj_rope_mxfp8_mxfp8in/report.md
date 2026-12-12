# Report: cuDNN SM100 projection GEMM with RoPE and MXFP8 outputs (MXFP8 input) migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
cudnn_sm100_proj_rope_mxfp8_mxfp8in --stages verify checkers faults --timeout 2400 --workers 16 --jobs 2` and
`--stages cost --timeout 3000 --workers 16` (`.scratch/migration-results/cudnn_sm100_proj_rope_mxfp8_mxfp8in/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the three approved changes (plan.md) on three structural cases (128, 256 and 2048 tokens; 2048 uses the x8 TMEM loads) | pass |

The generated CUDA of the 128-token case differs from the original's only by those changes (the moved arming arrive,
two `tcgen05.fence::after_thread_sync`, and `tcgen05.wait::ld`, `tcgen05.fence::before_thread_sync`, `warp_sync`).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| t128 | clean 14.7 s | clean | clean |
| t2048 | clean 85.5 s | Racecheck review: "TMEM lifetime conflict" (a reused accumulator, no `tcgen05.wait::ld`); Synccheck clean | clean |

t2048 is 2048 work items on 148 CTAs (up to 14 a CTA): the accumulator stages are reused. The TMA warp's
scale-factor stores (all 32 lanes, `bar.warp.sync`, `fence.proxy.async`) reach the MMA warp's `tcgen05.cp` through
the elected lane's `ab_full` give.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no epilogue wait on `acc_full` | t128 | error |
| no `warp_sync` between the lanes' tcgen05 fences and the elected `acc_empty` arrive | t2048 | error |
| no `bar.sync 1, 384` before the twelve warps read `sACC` | t128 | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time (the specialization admits 128, 256, 2048 and 4096 tokens).

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 128 tokens (128 CTAs) | 8.2 s | 9.3 s | 8.8 s | 1.1 |
| 256 tokens (148 CTAs) | 11.0 s | 16.6 s | 12.5 s | 1.5 |

Exponents: MK 0.83, floor 0.42, count-only 0.51. Every term's call count doubles at a flat cost per call (the largest,
`intra_access`, 1.72 and 1.85 us; `ledger` 23.1 and 22.4 us); the floor's wall time gains parallelism from 128 to 148
CTAs, as in the bf16-input port.

## GPU

Correctness (B200, local): every `CONFIGS` and `BENCH_CONFIGS` case matches the original byte for byte.
Performance (KCoral): 2048 tokens 1.001, 4096 tokens 0.998.
