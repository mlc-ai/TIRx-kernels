# Report: FlashInfer selective-state-update STP simple migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_mamba_ssu_stp_simple --stages verify checkers faults
--timeout 1800 --workers 8 --jobs 10` and `--stages cost --timeout 1800 --workers 16`
(`.scratch/migration-results/flashinfer_mamba_ssu_stp_simple/`). The local GPUs could not initialize CUDA, so
every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on six structural cases (both tilings, bf16, f16, f32, int16) | pass |

The program adds no instruction.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| tiled_base | clean 3.5 s | clean | clean |
| whole_base | clean 8.9 s | clean | clean |
| tiled_statef16 | clean 6.6 s | clean | clean |
| tiled_statef32 | clean 6.7 s | clean | clean |
| tiled_int16 | clean 6.8 s | clean | clean |
| whole_int16 | clean 9.1 s | clean | clean |
| tiled_philox10 | clean 6.6 s | clean | clean |
| tiled_z_no_bias_no_softplus | clean 6.6 s | clean | clean |
| tiled_no_update | clean 3.7 s | clean | clean |
| tiled_no_indices | clean 6.6 s | clean | clean |
| tiled_stride2 | clean 6.8 s | clean | clean |
| tiled_dst2d | clean 3.5 s | clean | clean |
| whole_pad4 | clean 6.3 s | clean | clean |
| tiled_no_d_dstate64_r1 | clean 6.5 s | clean | clean |
| tiled_dim128_dstate256 | clean 7.4 s | clean | clean |
| large_b64_h64_d64_s128_r8_base | clean 41.8 s | clean | clean |

`tiled`: 2 batch rows x 8 heads, 4 rows per CTA (256 CTAs); `whole`: 8 x 40, all 64 rows per CTA. The large
frontier is the original's base benchmark shape (64 x 64, 4096 CTAs).

Not checked: int16 state with padding. The scale staging reads the padding slot's scales at a negative offset,
outside the scale buffer, as FlashInfer's CUDA source does (`kernel_selective_state_update_stp.cuh` line 164);
PTX states nothing about it, so it is not reported as a defect, and MK reports the unresolvable address as
incomplete.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no CTA barrier after the staging | tiled_base | error: unordered write/read on the staged x |
| no CTA barrier before the outputs | whole_base | error: unordered write/read on `s_out` (lane 0 stores a warp's 16 partials, lanes 0-15 read them) |
| same | tiled_base | clean: one row per warp, stored and read by lane 0 |

## Checker cost

`COST_CASES`: 64 heads, base specialization, whole-DIM tiling; 16 workers, one case at a time. The launch's
third grid extent is a runtime argument; the cost cases bind it to its value for NumSim's floor.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| batch 8 (512 CTAs) | 1.45 s | 2.27 s | 1.21 s | 1.6 |
| batch 16 | 2.79 s | 4.61 s | 2.40 s | 1.7 |
| batch 64 | 11.2 s | 18.4 s | 8.67 s | 1.6 |

Exponents: MK 1.02 and 1.00, floor 0.94 and 1.00, count-only 0.99 and 0.93. The terms with a positive beta on the
first step (ledger 0.32, occurrence 0.58) are on second-scale totals and level off on the next step.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_mamba_ssu_stp_simple.py`: every `CONFIGS` entry against the original's output
and state pool) is pending.
<!-- /gpu -->
