# Report: DeepGEMM SM100 FP8/FP4 1D1D GEMM migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker with
predicated Mbarrier gives (`pred=`) and the `mapa_generic` arrive spelling. Evidence: `python -m mvtools.accept
deepgemm_sm100_fp8_fp4_gemm_1d1d --stages verify checkers faults --timeout 1800 --workers 8 --jobs 10` and
`--stages cost --timeout 1800 --workers 16` (`.scratch/migration-results/deepgemm_sm100_fp8_fp4_gemm_1d1d/`). The
local GPUs could not initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on the single-CTA cases (cta_group 1) | pass |
| marker erasure differs only by the repairs below on the pair cases and the prefix-sum case without zero padding | pass (approved difference) |

On a pair case the erased program differs from the original in five instructions: the two pair arrives gain
`.release.cluster` / `.relaxed.cluster`, the MMA's three waits on those rings become cluster scope.

## Defects of the original

1. **CTA-scope handoffs across the pair.** With `cta_group` 2 (every release configuration), CTA 1's transposer
   arrives on CTA 0's `with_sf` barrier and CTA 1's epilogue on CTA 0's `tmem_empty`, both with
   `mbarrier.arrive.b64` (release at CTA scope), and CTA 0's MMA waits `acquire.cta`. A CTA scope in CTA 1 does not
   contain CTA 0's thread, so the pair is not morally strong (PTX ISA 9.3 §8.7): CTA 1's transposed scale factors
   are not ordered before CTA 0's UTCCP copies from them, nor CTA 1's accumulator loads before CTA 0's next MMAs
   into the same columns (§8.7.1). DeepGEMM's source arrives the same way (`arrive(0u)`). Repair: cluster scope on
   both handoffs (relaxed for the Tensor Memory one, ordered by the source's tcgen05 fences).
2. **Unordered scale-factor copies with an effective M.** Swap-AB with the prefix-sum M layout and no zero
   padding narrows the MMA's N on a group's last block; the MMAs then read only the first SFA chunk, but the
   second is still copied. No MMA follows that copy in PTX's pipeline table (`cp -> cp` is not a pair, 9.7.18.6.2)
   and the thread observes its completion only `stages` K blocks later, so it and the next item's copy into the
   same columns are unordered writes (§8.7.1, `mcontig_g2_m129_psum`). DeepGEMM's source copies the same way.
   Repair: in those configurations a chunk's copy is also predicated on `chunk * 128 < effective M`; an uncopied
   chunk is never read.

Upstream Racecheck and Synccheck model neither scope nor the tcgen05 pipeline and report neither defect.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. Each frontier specializes the shared kernel through one public entry.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| dense_m256_n128_k512 | clean 3.3 s | clean | clean |
| dense_m512_n256_k2048 | clean 4.3 s | review | review |
| dense_swap_m32_n256_k1024 | clean 3.2 s | review | review |
| dense_mnmn_fp32_acc | clean 3.2 s | review | review |
| dense_bfp4 | clean 3.3 s | clean | clean |
| dense_acc_bf16 | clean 3.3 s | review | review |
| dense_swap_kmn | clean 3.2 s | review | review |
| dense_m200_n96_k640_sm4 | clean 3.1 s | review | review |
| bmm_bhr_hdr_bhd | clean 3.3 s | clean | clean |
| bmm_bhd_hdr_bhr | clean 3.5 s | clean | clean |
| bmm_bhd_bhr_hdr | clean 3.3 s | clean | clean |
| mcontig_g2_m129 | clean 3.9 s | review | review |
| mcontig_g2_m129_psum | clean 3.7 s | review | review |
| mcontig_g2_m129_psum_zp | clean 3.8 s | review | review |
| mcontig_g2_m129_bfp4 | clean 3.8 s | review | review |
| mcontig_g2_m129_bmn | clean 3.8 s | review | review |
| masked_e128_0_129 | clean 3.4 s | review | review |
| masked_e20_1_31 | clean 3.2 s | review | review |
| masked_e128_bfp4 | clean 3.6 s | review | review |
| kgroup_gran32_al32 | clean 3.2 s | clean | clean |
| kgroup_gran128_al128_empty | clean 3.2 s | clean | clean |
| kgroup_gran32_al160_psum_short | clean 3.2 s | clean | clean |
| kgroup_gran128_al224_psum | clean 3.3 s | clean | clean |
| large_dense_n7168_acc | clean 9.0 s | review | review |
| large_dense_m240_n8192 | clean 8.9 s | review | review |

Upstream "review" (original and erased program alike): where a tile's M or N is not a multiple of 128, the
scale-factor area rounds it up and the transposer reads the rows the TMA box does not fill, on each stage's first use
(560 reads per CTA on `dense_m512_n256_k2048`: 80 rows x 7 stages); the MMAs never use them. PTX does not forbid the
read.

Frontiers: dense (pairs along M and along N, swap-AB, MN-major A and B with FP32 output, accumulation, FP4 B,
partial tiles on 4 CTAs), batched (the three einsum forms), M-grouped contiguous (indexed, prefix-sum with and
without zero padding, FP4 B, MN-major B), M-grouped masked (empty, tiny and partial groups, FP4 B), K-grouped (both
granularities, tail alignments, an empty group, a short first group, prefix-sum). Large: release geometry on the
full 148-CTA grid, persistent (256 blocks): N 7168 with accumulation at M 1024; M 240 at N 8192.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| the transposer's pair handoff back at CTA scope | dense_m256_n128_k512 | error: cross-CTA handoff narrower than cluster scope (M-scope) |
| the epilogue's pair handoff back at CTA scope | dense_m512_n256_k2048 | error: same, on `tmem_empty` |
| every SFA chunk copied (the copy repair removed) | mcontig_g2_m129_psum | error: unordered write/write on the scale-factor columns |
| same | mcontig_g2_m129_psum_zp | clean: N is not narrowed |

## Checker cost

`COST_CASES`: the release geometry of M 4096, N 7168, K 2048 (128 x 224 tiles, 6 stages, pairs) on 148 CTAs, N
7168, K 1024, M growing; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| M 1024 | 1.22 s | 2.06 s | 1.56 s | 1.7 |
| M 2048 | 2.21 s | 3.80 s | 2.31 s | 1.7 |
| M 4096 | 3.85 s | 5.98 s | 3.43 s | 1.6 |

Exponents: MK 0.88 and 0.66, floor 0.86 and 0.80. The largest terms (async access, dispatch, ledger) have alpha
1.00 and beta below 0.1 on the second step; the terms above the count-only exponent are the linear ones, the
count-only run being dominated by fixed costs at these sizes.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_deepgemm_sm100_fp8_fp4_gemm_1d1d.py`: every public entry's own `run_test` over its
`CONFIGS`, against DeepGEMM, with the kernel built from `program.py`) is pending.
<!-- /gpu -->
