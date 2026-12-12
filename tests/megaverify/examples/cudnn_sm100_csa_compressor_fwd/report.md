# Report: cuDNN SM100 CSA compressor forward migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
cudnn_sm100_csa_compressor_fwd --stages verify checkers faults --timeout 1200 --workers 16 --jobs 4` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/cudnn_sm100_csa_compressor_fwd/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on five structural cases (coff 1 and 2 at head dims 128, 65 and 512) | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| c2_d128_two_seqs | clean 3.2 s | clean | clean |
| c1_d128_two_seqs | clean 3.0 s | clean | clean |
| c2_d65_vec1 | clean 2.9 s | clean | clean |
| c1_d65_vec1 | clean 3.0 s | clean | clean |
| c2_d512_four_col_groups | clean 3.1 s | clean | clean |
| c2_short_and_empty | clean 3.0 s | clean | clean |
| c2_padding_blocks | clean 3.0 s | clean | clean |
| c1_padding_blocks | clean 2.9 s | clean | clean |
| large_b3_s8192_d512_c2 | clean 120 s | Racecheck over the 1200 s limit; Synccheck clean (68 s) | as the original |

The large frontier is the original's largest benchmark shape (three 8192-token sequences, head dim 512, coff 2:
6144 x 4 CTAs, 1.57M threads).

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no take of the window's score and kv slices | c2_d128_two_seqs | error |
| the out slice declared one element short | c1_d128_two_seqs | error |

## Checker cost

`COST_CASES`: 2048-token sequences, head dim 128, coff 2; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 1 sequence (512 x 2 CTAs) | 0.79 s | 1.60 s | 0.49 s | 2.0 |
| 2 sequences | 1.50 s | 2.58 s | 0.93 s | 1.7 |
| 4 sequences | 3.13 s | 5.46 s | 2.01 s | 1.7 |

Exponents: MK 0.69 and 1.08, floor 0.93 and 1.06, count-only 0.92 and 1.11. The largest term is the Launcher
ledger: about 28 piece operations per thread (the window's ape, score and kv slices), at a per-call cost that does
not grow.

## GPU

Correctness (B200, local): the sampled `CONFIGS` and `BENCH_CONFIGS` cases match the original byte for byte, guard
elements included. The original's own test puts `out` 32 bytes into its guarded backing, which tvm-tirx 0.1.0 rejects
(64-byte tensor alignment); the comparison uses 64-byte guards.
Performance (KCoral): every `BENCH_CONFIGS` case is within 1.000-1.001 of the original.
