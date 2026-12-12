# Report: FlashAttention-4 forward migration

The checks for [plan.md](plan.md), run on 2026-11-18 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept flash_attention4 --stages verify
checkers faults --timeout 2400 --workers 8 --jobs 4` and `--stages cost --timeout 2400 --workers 8`
(`.scratch/migration-results/flash_attention4/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the changes of plan.md on the five small frontiers | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| s256_h1 | clean 5.4 s | Racecheck review | Racecheck review |
| s512_h1 (two tasks, the K/V ring wraps) | clean | Racecheck review | Racecheck review |
| s256_h4kv1 (GQA 4) | clean | Racecheck review | Racecheck review |
| s256_h1_causal | clean 5.4 s | Racecheck review | Racecheck review |
| s256_h4kv1_causal | clean | Racecheck review | Racecheck review |
| large_s256_h150 (150 tasks on 148 CTAs) | clean | Racecheck and Synccheck error | Racecheck review |

Upstream's error on the original is plan.md's change 1: `setmaxnreg_missing_warpgroup_sync`, "all warps in the
warpgroup must synchronize explicitly before a subsequent setmaxnreg instruction". Racecheck's review on both kernels
is its own limit: it "cannot determine whether the earlier tcgen05.ld completed through a true register dependency
before the conflicting reuse". MK times without a number include the checker's first compilation (55-67 s).

The checker module MK generates is 1.05-1.06 times the original's (s256_h1 7.26 MB against 6.82 MB, causal 8.83 MB
against 8.40 MB, large 7.27 MB against 6.82 MB): the annotations are not expanded per lane or per task.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no `tcgen05.wait::ld` before softmax returns S | s256_h1 | error |
| no `tcgen05.fence::before_thread_sync` before softmax publishes P | s256_h1 | error |
| no `tcgen05.fence::after_thread_sync` before the correction rescale | s256_h1_causal | error |
| no `tcgen05.wait::ld` before the rescale returns O | s256_h1_causal | error |
| no `tcgen05.wait::ld` before the epilogue returns O | s512_h1 | error |
| the O box a store writes declared one row short | s256_h1 | error |

## Checker cost

`COST_CASES`: 8 workers, one case at a time (one head, non-causal).

| Case | Floor | MK | MK / floor |
|---|---:|---:|---:|
| 512 keys | 0.43 s | 0.53 s | 1.24 |
| 1024 keys | 0.76 s | 0.91 s | 1.20 |
| 2048 keys | 1.68 s | 1.85 s | 1.10 |

Real shapes (32 heads, GQA 1, 16 workers, machine load about 40; MK clean on each):

| Case | Floor | MK | MK / floor |
|---|---:|---:|---:|
| S 2048 (256 tasks on 148 CTAs) | 28.5 s | 43.3 s | 1.52 |
| S 2048, causal | 25.8 s | 40.1 s | 1.56 |
| S 4096 (512 tasks) | 106.2 s | 135.4 s | 1.27 |

## GPU

Correctness (B200, local): every `CONFIGS` case matches the original byte for byte (32 cases).

Performance (KCoral, `CONFIGS`, 32 cases): geometric mean 0.991, range 0.920-1.024. The non-causal 1024-token
cases are 1.013-1.024; every other case is 0.920-1.014.
