# Report: cuDNN SM100 projection GEMM with RoPE and MXFP8 outputs (bf16 input) migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
cudnn_sm100_proj_rope_mxfp8_bf16in --stages verify checkers faults --timeout 1800 --workers 16 --jobs 2` and
`--stages cost --timeout 3000 --workers 16` (`.scratch/migration-results/cudnn_sm100_proj_rope_mxfp8_bf16in/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the three approved changes (plan.md) on three structural cases (128 tokens, both w layouts; 256 tokens) | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| t128_w_out_in_false | clean 50 s | clean | clean |
| t128_w_out_in_true | clean 52 s | clean | clean |
| t384_w_out_in_false | clean 31 s | Racecheck review: "TMEM lifetime conflict" (a reused accumulator, no `tcgen05.wait::ld`); Synccheck clean | clean |

t384 is 384 work items on 148 CTAs, up to three a CTA: an accumulator stage returns to the MMA warp and is reused.
Upstream does not check the tcgen05 fences; MK requires them (PTX 9.3 9.7.17.6.4.4).

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no epilogue wait on `acc_full` | t128_w_out_in_true | error |
| no `warp_sync` between the lanes' tcgen05 fences and the elected `acc_empty` arrive | t384_w_out_in_false | error |
| no `bar.sync 1, 384` before the twelve warps read `sACC` | t128_w_out_in_false | error |

## Checker cost

`COST_CASES`: w (out, in) layout; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 128 tokens (128 CTAs) | 9.6 s | 10.5 s | 9.6 s | 1.1 |
| 256 tokens (148 CTAs) | 12.8 s | 17.1 s | 14.3 s | 1.3 |
| 384 tokens | 15.4 s | 22.8 s | 18.0 s | 1.5 |

Exponents: MK 0.70 and 0.71, floor 0.41 and 0.45, count-only 0.58 and 0.58. Every term's call count grows with the
work items (x2, x3) at a flat cost per call (the largest, `intra_access`, 1.77, 1.87, 1.94 us; `ledger` 49, 42,
43 us); the ratio rises because the floor's wall time gains parallelism from 128 to 148 CTAs.

## GPU

Correctness (B200, local): every `CONFIGS` and `BENCH_CONFIGS` case matches the original byte for byte.
Performance (KCoral, two runs): every `BENCH_CONFIGS` case is within 0.997-1.010 of the original; the same shape
varies by up to 1% between runs.
