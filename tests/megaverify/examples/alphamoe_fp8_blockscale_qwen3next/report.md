# AlphaMoE Qwen3-Next FP8 validation report

Acceptance date: 2026-11-08. This report covers the migration of the accepted
AlphaMoE decomposition to the standalone-TIRx source and current task/link
APIs. The source, migration boundary, and design record are in
[plan.md](plan.md).

## Result

Accepted. Source/structure verification passed, all ten migrated mkcheck
frontiers were clean, all six injected faults were detected, all eight local
GPU correctness cases passed, and the six official KCoral performance cases
were measured against the pinned upstream original.

One upstream Racecheck result is explicitly schedule-dependent: the M128
release-grid frontier produced both `error` and `clean` on consecutive runs.
The old accepted report records the same behavior. The acceptance contract
therefore allows that upstream cell to be either `clean` or `error`; migrated
mkcheck and upstream Synccheck remain required to be clean.

## Source and structural verification

The complete pinned original has SHA-256
`479414f2c88cfa542153d205adeb726e59331002971b4b5b73a3a927ad5992d5`.
The observed hash matched. The three representative marker-erasure checks
matched their declared approved-difference result for M1, M8, and M32 reuse.

The current engine's immediate launcher-release semantics exposed a latent M1
annotation lifetime issue in the accepted port. The migration retains each
warp's exact input/activation fragments until its real publication and keeps
the four AMAX scratch words until the existing post-drain four-warp join. No
new GPU synchronization instruction was introduced for this repair.

## Checker matrix

The formal local run used eight workers and a 300 s hard limit per isolated
cell. Times below are end-to-end cell wall time. Racecheck examines the pinned
original, so its known gpu-scope strong-access errors are expected and do not
describe migrated mkcheck failures.

| Frontier | mkcheck | Racecheck | Synccheck |
|---|---:|---:|---:|
| M1, two routes, eight-CTA reduction | clean 4.00 s | expected error 1.34 s | clean 0.80 s |
| M8 release grid | clean 16.86 s | expected error 5.13 s | clean 2.45 s |
| M16 release grid | clean 91.09 s | expected error 12.87 s | clean 9.97 s |
| M32 release grid | clean 83.50 s | expected error 17.72 s | clean 7.98 s |
| M64 release grid | clean 111.88 s | expected error 6.26 s | clean 6.65 s |
| M128 release grid | clean 147.70 s | clean/error allowed 7.25 s | clean 7.23 s |
| M8, six-task reuse | clean 15.82 s | expected error 14.15 s | clean 3.46 s |
| M32, four-item reuse | clean 124.58 s | expected error 16.16 s | clean 4.16 s |
| M64, four-item reuse | clean 115.13 s | clean 5.64 s | clean 3.66 s |
| M128, four-item reuse | clean 182.10 s | expected error 6.73 s | clean 4.34 s |

No cell reached the 300 s limit.

## Checker performance versus the old accepted example

The old report recorded mkcheck execution only, not full cell wall time. The
comparable current number is the native checker execution component. The
shared host was heavily loaded, so this is an observed regression, not a
controlled attribution to one engine change.

| Frontier | Old native | Current native | Current / old |
|---|---:|---:|---:|
| M1 release | 2.5 s | 3.6 s | 1.43x |
| M8 release | 10.4 s | 15.4 s | 1.48x |
| M16 release | 56.5 s | 87.7 s | 1.55x |
| M32 release | 53.3 s | 80.5 s | 1.51x |
| M64 release | 68.2 s | 108.0 s | 1.58x |
| M128 release | 105.2 s | 144.3 s | 1.37x |
| M8 six-task reuse | 12.6 s | 14.5 s | 1.15x |
| M32 four-item reuse | 27.6 s | 30.2 s | 1.09x |
| M64 four-item reuse | 88.0 s | 109.9 s | 1.25x |
| M128 four-item reuse | 134.1 s | 176.8 s | 1.32x |

Native execution totals were 558.4 s old and 770.9 s current, an observed
1.38x increase. A controlled idle-host rerun is required before assigning the
difference to the rebased engine rather than host contention.

## Fault-injection controls

Every transient mutation changed the traced program and returned the expected
mkcheck error.

| Injected fault | Frontier | Result |
|---|---|---|
| remove final TMEM load wait | M1 | error |
| remove input proxy fence | M1 | error |
| remove rank-exchange join | M8 release | error |
| remove route-acquire CTA join | M64 release | error |
| remove accumulator load wait | M64 four-item reuse | error |

## Local GPU correctness

The test adapter reuses each side's packaged setup/launcher instead of
reconstructing persistent workspaces. On a local B200, all eight cases passed:
M1, M8, M16, M32, M64, and M128 official inputs plus the M1 and M128 hot-expert
inputs. Each migrated result was byte-identical to the pinned original and was
also checked against the independent numerical oracle. The complete pytest run
reported 8 passed in 109.50 s; this is test/setup wall time, not kernel time.

## Generated code spot check

For M16, local source/SASS generation produced 12,472 migrated instructions
and 12,144 original instructions. Both use 168 registers; migrated/original
stack usage is 416/424 bytes. The accepted Counter lowering uses relaxed row
polling followed by one acquire, while the migrated code also retains its
documented reclamation waits and synchronization repairs. The instruction
count alone does not explain the measured speedup.

## KCoral GPU performance

KCoral was used only for timing. Measurements used one case per request on an
NVIDIA B200 (148 SMs), ten rounds and 50 calls per measurement. Persistent PDL
launches were serialized; the profiler reports only CUDA kernel device time.
Every candidate/original measurement has an original/original self control.

| Case | Migrated | Original | Migrated / original | Original / itself | Old migrated |
|---|---:|---:|---:|---:|---:|
| M1 | 5.27 us | 5.25 us | 1.004 | 1.001 | 5.34 us |
| M8 | 16.34 us | 16.36 us | 0.999 | 1.000 | 15.96 us |
| M16 | 22.16 us | 23.17 us | 0.956 | 0.998 | 23.20 us |
| M32 | 34.44 us | 34.45 us | 1.000 | 1.000 | 35.18 us |
| M64 | 52.82 us | 52.82 us | 1.000 | 0.999 | 52.55 us |
| M128 | 67.01 us | 66.97 us | 1.001 | 1.000 | 66.21 us |

M1, M8, M32, M64, and M128 are at parity within 0.4%. M16 is 4.4% faster than
the current original, outside the self-control noise. Absolute comparison with
the old run varies from -4.5% to +2.4% and is not a same-run performance
comparison; the paired current ratios are the acceptance metric.
