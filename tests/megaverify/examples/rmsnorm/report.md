# RMSNorm validation report

Acceptance date: 2026-11-08. The decomposition under test is the inherited
two-task plan in [plan.md](plan.md), applied to the pinned original recorded by
[plan.md](plan.md#pinned-original).

The validation pipeline is declared by `frontier.py` and run by
`mvtools/example.py`. It covers source identity, structural equality, checker
frontiers, negative controls, checker performance, generated code, and GPU
correctness/performance.

## Toolchain and source identity

The source and toolchain are pinned by [plan.md](plan.md) and the repository
toolchain configuration. For hidden sizes 128, 4096, 5120, and 8192, erasing
the task/link metadata from `program.py` produces a TIR function structurally
equal to `original.py`.

## Checker matrix

All five formal frontiers were clean under MK checker, Racecheck, and
Synccheck. MK reports completed the trace, local, skeleton, and link-contract
axes.

## Checker performance

The dedicated comparison ran each frontier/checker pair in an independent
process with a 100 s hard timeout, 16 workers, and three repetitions. The table
reports median end-to-end wall time. MK checker consumes the migrated annotated
program; the two upstream checkers consume the pinned unmodified original.

| Frontier | MK checker | Upstream Racecheck | MK / Racecheck | Upstream Synccheck | MK / Synccheck |
|---|---:|---:|---:|---:|---:|
| h128_b1 | 0.196 s | 0.110 s | 1.785x | 0.107 s | 1.827x |
| h128_b160 | 0.144 s | 0.110 s | 1.305x | 0.111 s | 1.294x |
| h4096_b160 | 0.351 s | 0.298 s | 1.178x | 0.250 s | 1.405x |
| h5120_b160 | 0.349 s | 0.494 s | 0.708x | 0.268 s | 1.305x |
| h8192_b160 | 0.428 s | 0.444 s | 0.962x | 0.375 s | 1.139x |

All 45 runs were clean and no process reached the timeout. Across these
frontiers, MK checker wall time was 0.708--1.785x Racecheck and
1.139--1.827x Synccheck.

## Fault-injection controls

Each control deletes exactly one source barrier from a transient copy of the
migrated program and checks h128 (one warp) and h4096 (eight warps).

| Removed barrier | h128_b160 | h4096_b160 |
|---|---|---|
| first `bar.sync 0` | clean, expected | error: unordered partial read/write |
| second `bar.sync 0` | error: launch give precedes a participant access | error: stats access has no declared permission after give |
| `bar.sync 1` | error: launch give precedes a participant access | error: same cross-row reuse failure |

All six observed verdicts matched the expected verdicts.

## Generated code

The local codegen stage produced an empty CUDA diff for all four representative
hidden sizes. Original and migrated SASS instruction counts were identical:

| Case | Original | Migrated |
|---|---:|---:|
| h128_b128 | 136 | 136 |
| h4096_b128 | 208 | 208 |
| h5120_b128 | 264 | 264 |
| h8192_b128 | 296 | 296 |

## GPU correctness and performance

KCoral correctness passed all 40 accepted cases without skips.

Paired profiler measurements used ten rounds and 50 calls per measurement on
an NVIDIA B200. Each candidate/original run has an original/original self
control in the retained evidence.

| Case | Original (us) | Migrated (us) | Migrated / original | Original / itself |
|---|---:|---:|---:|---:|
| h128_b1 | 1.74 | 1.73 | 0.998 | 0.997 |
| h128_b128 | 2.16 | 2.16 | 1.000 | 1.000 |
| h128_b4113 | 14.27 | 14.27 | 1.000 | 1.000 |
| h128_b16384 | 51.76 | 51.76 | 1.000 | 1.000 |
| h4096_b1 | 2.09 | 2.08 | 0.998 | 0.998 |
| h4096_b128 | 2.60 | 2.60 | 1.000 | 1.000 |
| h4096_b4113 | 34.44 | 34.43 | 1.000 | 1.000 |
| h4096_b16384 | 154.46 | 154.49 | 1.000 | 1.000 |
| h8192_b1 | 2.64 | 2.64 | 0.999 | 0.999 |
| h8192_b128 | 3.22 | 3.22 | 1.001 | 1.000 |
| h8192_b4113 | 69.51 | 69.47 | 0.999 | 0.999 |
| h8192_b16384 | 261.58 | 261.54 | 1.000 | 0.999 |
