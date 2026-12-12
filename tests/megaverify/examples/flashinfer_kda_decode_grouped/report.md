# Report: FlashInfer grouped-CTA recurrent-KDA decode migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_kda_decode_grouped --stages verify checkers faults
--timeout 1800 --workers 8 --jobs 10` and `--stages cost --timeout 1800 --workers 16`
(`.scratch/migration-results/flashinfer_kda_decode_grouped/`). The local GPUs could not initialize CUDA, so every
check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on all ten structural cases | pass (the repair below) |

## Defect of the original

As in the one-warp sibling: a padding row (slot −1) clamps `slot0` to 0 and loads slot 0's tile, while the CTA of
the row owning slot 0 (decode: row 0's committed slot; verify: row 0's token-0 scratch slot) writes it back in
place with no order: a cross-CTA read/write data race (PTX ISA 9.3 §8.7.1); the loaded values are unused.
FlashInfer's `_grouped_kda_kernel` (f2e04400, `recurrent_kda.py:551-574`) loads the same way, and the original's
own `dec_hv16_b7_padded` and `ver_t8_hv16_b4_padded` reach it. Upstream Racecheck reports it on the original
(decode: warps 932 and 1316; verify: warps 264 and 328) and is clean on the repaired program. Repair: a padding
row loads its first token's q row in place of state, selecting only the address (no branch), so the loads issue
as in the original.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| dec_hv16_b4 | clean 7.9 s | clean | clean |
| dec_hv16_b4_sp | clean 7.9 s | clean | clean |
| dec_hv16_b7_padded | clean 5.2 s | Racecheck error (the defect); Synccheck clean | clean |
| dec_hv16_b6_empty | clean 9.1 s | clean | clean |
| dec_hv16_b4_orphan | clean 8.2 s | clean | clean |
| dec_hv12_b8 | clean 8.8 s | clean | clean |
| ver_t8_hv16_b4 | clean 9.8 s | clean | clean |
| ver_t2_hv16_b8_sp | clean 13.0 s | clean | clean |
| ver_t8_hv16_b4_padded | clean 8.1 s | Racecheck error (the defect); Synccheck clean | clean |
| ver_t4_hv16_b8_s6 | clean 20.6 s | clean | clean |
| large_ver_t8_hv16_b32 | clean 68.3 s | clean | clean |

Decode (T = 1, 128 threads) and verify (T > 1, 64 threads); both gates; an empty row (`in_row` false: the R take
of slot0's tile); the orphan suffix (`zero_orphans`); a scratch stride above T; 2048 CTAs in the large frontier.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the repair removed (padding rows load slot 0) | dec_hv16_b7_padded, ver_t8_hv16_b4_padded | error: the padding row reads state it holds no permission for |

## Checker cost

`COST_CASES`: verify, T = 8, 16 heads; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 4 rows (256 CTAs) | 1.90 s | 2.78 s | 1.88 s | 1.5 |
| 16 rows | 7.77 s | 11.0 s | 7.56 s | 1.4 |
| 64 rows | 32.4 s | 45.9 s | 31.0 s | 1.4 |

Exponents: MK 1.00 and 1.03, count-only 1.00 and 1.02, floor 1.02 and 1.03. The terms above the count-only
exponent are small (`occurrence`, alpha 1.00 + beta 0.50, is under 1% of MK).

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_kda_decode_grouped.py`: every `CONFIGS` entry against the original's outputs and
state pool) is pending.
<!-- /gpu -->
