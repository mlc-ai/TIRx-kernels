# Report: MoE fp8 migration

## Result

Accepted on 2026-11-08 under the standalone-TIRx toolchain pinned in
`toolchain.toml`. Source/structure verification passed, all nine checker cells
met their expected verdicts, all four injected faults were detected, GPU
correctness passed, and the five-case KCoral performance matrix completed.

## Source and generated program

`original.py` matches the SHA-256 recorded in [plan.md](plan.md). The old
accepted `examples/moe_fp8` and this migration have the same ordered builtin
instruction stream under their respective toolchains, apart from the renamed
cluster-rank read (`cluster_ctaid_x` versus
`fetch_register_cluster_ctaid_x`) and its different common-subexpression
elimination.

The stricter rebased engine exposed two annotation defects during the final
run:

- every math warp had declared the entire accumulator/TMEM-scale payload, so
  one warp could release bytes while peers still loaded them;
- exit Counter word 3 had no explicit launch-value declaration, although the
  host and the source reset guarantee zero at every launch.

The final program partitions the TMEM payload into disjoint per-warp regions
and declares Counter launch value zero. Both are checker metadata. Marker
erasure of the pre-fix and final programs is structurally equal at 2, 4, and
148 CTAs, so these repairs add no CUDA instruction or synchronization.

## Checker matrix

The formal run used eight workers and a 300 s hard limit per isolated cell.
Each entry is `wall / native execution`; wall includes frontend, artifact
generation, loading, and native execution.

| Frontier | mkcheck (migrated) | Racecheck (original) | Synccheck (original) |
|---|---:|---:|---:|
| `t1_ctas2` | clean 21.66 / 18.36 s | clean 98.32 / 95.58 s | clean 5.23 / 2.36 s |
| `t16_ctas4` | clean 77.30 / 9.63 s | clean 46.50 / 43.99 s | clean 4.54 / 1.56 s |
| `t129_ctas4` | clean 86.84 / 13.66 s | clean 48.88 / 46.09 s | clean 5.85 / 2.64 s |

No cell reached the limit. The large gap between mkcheck wall and native time
for `t16`/`t129` is cold artifact construction, not checker execution.

Compared with the old example's warm mkcheck execution measurements, the
current native times are slower on this host:

| Frontier | Old native | Current native | Current / old |
|---|---:|---:|---:|
| `t1_ctas2` | 14.2 s | 18.36 s | 1.29x |
| `t16_ctas4` | 7.6 s | 9.63 s | 1.27x |
| `t129_ctas4` | 10.4 s | 13.66 s | 1.31x |

This is an observed checker regression; the run does not attribute it solely
to engine code versus host load.

## Soundness controls

Every mutation changed the traced program and produced the expected error:

| Injected change | Frontier | Result |
|---|---|---|
| remove the restricted release fence before `scales_ready` | `t1_ctas2` | release/acquire error |
| change `scales_ready` to CTA scope | `t1_ctas2` | cluster-scope error |
| change `record_peer` to CTA scope | `t1_ctas2` | cluster-scope error |
| remove `tcgen05.fence::before_thread_sync` before `acc_free` | `t1_ctas2` | TCGen error |

## GPU correctness

The complete local B200 matrix passed all 21 `CONFIGS` and `BENCH_CONFIGS`
cases: the migrated output matched the original byte for byte on the same
prepared inputs, including repeated launches that share the sense-reversing
`sync_ctr`. After the final annotation-only repair, `t7_correctness` passed
again in 25.10 s test wall time; marker-erasure equality at 2, 4, and 148 CTAs
establishes that the complete device program is unchanged.

## KCoral GPU performance

KCoral port 8901 was used only for timing. The final source snapshot ran on an
exclusive NVIDIA B200 with 148 SMs, ten rounds and 50 calls per measurement.
Profiler device time excludes fills and copies. Each paired
candidate/original result has an original/original self control.

| Case | Migrated | Current original | Ratio | Original / itself | Old migrated | Old original | Old ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t1` | 41.78 us | 45.01 us | 0.928 | 1.003 | 41.01 us | 40.31 us | 1.017 |
| `t32` | 198.07 us | 198.11 us | 1.000 | 1.000 | 195.99 us | 193.80 us | 1.011 |
| `t62` | 227.44 us | 227.28 us | 1.001 | 1.000 | 226.12 us | 223.07 us | 1.014 |
| `t901` | 264.92 us | 265.57 us | 0.998 | 1.000 | 268.60 us | 266.54 us | 1.008 |
| `t14107` | 697.54 us | 677.68 us | 1.029 | 1.002 | 728.73 us | 703.36 us | 1.036 |

`t32`, `t62`, and `t901` are at parity; `t1` is 7.2% faster in the current
paired run. The large input remains 2.9% slower, close to the old accepted
3.6% result and outside the 0.2% self-control offset. Absolute old/current
microseconds are from different runs and are included for context; the
same-run paired ratio is the acceptance metric.
