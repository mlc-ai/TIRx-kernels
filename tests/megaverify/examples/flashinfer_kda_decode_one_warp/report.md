# Report: FlashInfer one-warp recurrent-KDA decode migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_kda_decode_one_warp --stages verify checkers faults
--timeout 1800 --workers 8 --jobs 8` and `--stages cost --timeout 1800 --workers 16`
(`.scratch/migration-results/flashinfer_kda_decode_one_warp/`). The local GPUs could not initialize CUDA, so every
check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on all six structural cases | pass (the repair below) |

## Defect of the original

A padding row (`ssm_state_indices` −1, CUDA-graph padding) clamps its slot to 0 and loads slot 0's state tile into
registers; its output is predicated off and its write-back skipped. When an active sequence uses slot 0, that
sequence's CTA for the same head and V tile writes the tile back in place, with no order against the padding
row's load: a read/write data race across CTAs (PTX ISA 9.3 §8.7.1). The loaded values are unused, so outputs are
unaffected. FlashInfer's `recurrent_kda.py` (f2e04400, lines 257-300) clamps and loads the same way; the
original's own configuration `hv16_b16_tr16_lb_padded` (slots `0..10`, five rows −1) reaches it. Upstream
Racecheck reports it on the original (unordered write/read on the state pool between warps 55 and 1975) and is
clean on the repaired program. Repair: a padding row loads its own q row's first 16 bytes in place of state,
selecting only the address (no branch), so the loads issue as in the original.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| hv16_b8_tr8_lb | clean 5.7 s | clean | clean |
| hv16_b12_tr16_lb | clean 6.2 s | clean | clean |
| hv16_b8_tr8_sp | clean 6.0 s | clean | clean |
| hv12_b16_tr16_lb | clean 7.1 s | clean | clean |
| hv16_b16_tr16_lb_padded | clean 8.1 s | Racecheck error (the defect); Synccheck clean | clean |
| hv16_b16_tr16_lb_strided | clean 10.0 s | clean | clean |
| large_hv16_b64_tr16_lb | clean 24.1 s | clean | clean |

`TILE_ROWS` 8 with the tree reduction (128 sequence-heads, 2048 CTAs) and 16 with dual accumulation; the Kimi K3
lower-bound and the softplus gates; 12 heads; a slot stride padded by 16; the large frontier has 8192 CTAs.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the repair removed (padding rows load slot 0) | hv16_b16_tr16_lb_padded | error: the padding row reads state it holds no permission for (the active sequence's CTA holds it W) |

## Checker cost

`COST_CASES`: 16 heads, Kimi K3 gate; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 16 sequences (2048 CTAs) | 3.64 s | 2.00 s | 2.28 s | 0.5 |
| 32 sequences | 6.91 s | 4.31 s | 4.64 s | 0.6 |
| 64 sequences | 14.6 s | 9.36 s | 10.2 s | 0.6 |

Exponents: MK 1.11 and 1.12, count-only 1.03 and 1.14, floor 0.93 and 1.08; no term grows faster than the
count-only engine.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_kda_decode_one_warp.py`: every `CONFIGS` entry against the original's outputs
and state pool) is pending.
<!-- /gpu -->
