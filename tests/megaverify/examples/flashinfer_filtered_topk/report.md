# Report: FlashInfer filtered top-k migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_filtered_topk --stages verify checkers faults
--timeout 1800 --workers 8 --jobs 10` and `--stages cost --timeout 1800 --workers 16`
(`.scratch/migration-results/flashinfer_filtered_topk/`). The local GPUs could not initialize CUDA, so every check
ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on six structural cases (four unified, two finalizer) | pass |

The program adds no instruction.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased. `finalize_` frontiers check the finalizer launch; the others the unified kernel.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| f32_plain_r2_l4096_k256 | clean 3.6 s | clean | clean |
| f32_plain_det_r2_l4096_k256 | clean 3.6 s | clean | clean |
| f16_plain_r2_l2048_k512 | clean 3.3 s | clean | clean |
| bf16_plain_r2_l4096_k128_tie_heavy | clean 3.2 s | clean | clean |
| f32_plain_r1_l131072_k256_quantized | clean 5.5 s | clean | clean |
| f32_plain_tsmall_r2_l4096_k256 | clean 3.7 s | clean | clean |
| f32_plain_r2_l4096_k1 | clean 3.5 s | clean | clean |
| f32_plain_tlarge_r2_l4096_k2048 | clean 3.6 s | clean | clean |
| f32_pt_r4_l4096_k256_rs_pts_r2b | clean 3.4 s | clean | clean |
| f32_pt_det_r2_l4096_k256 | clean 3.7 s | clean | clean |
| f32_rag_r2_l4096_k256 | clean 3.7 s | clean | clean |
| f32_rag_r2_l4096_k256_trivial | clean 3.6 s | clean | clean |
| f32_plain_r2_l4096_k256_dsa | clean 3.4 s | clean | clean |
| finalize_f32_plain_det_r2_l4096_k256 | clean 3.1 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| finalize_f16_plain_det_r2_l4096_k512 | clean 3.2 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| finalize_f32_pt_tsmall_r4_l4096_k256_r2b | clean 3.1 s | crash | crash |
| finalize_f32_rag_det_r2_l4096_k256 | clean 3.1 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| large_f32_plain_r16_l65536_k2048 | clean 5.0 s | clean | clean |
| large_f32_plain_r256_l8192_k256 | clean 15.3 s | Racecheck clean; Synccheck incomplete | Racecheck clean; Synccheck incomplete |

Upstream on the finalizer: Racecheck asks for review on the sort's shared union (read through one view after a
write through another; MK tracks bytes); the transform-only finalizer declares a shared pool with no allocation,
which the upstream NumSim build fails to compile ("cannot find value `numsim_cta_shared_backing`"), on both
programs. On 256 rows of 8192 (the benchmark matrix's largest rows x length) upstream Synccheck stops at its 10^6
events per run (1,118,592), on both programs. The unified kernel's overflow fallbacks are reached by the tie-heavy bf16 row and the quantized fp32 row
of 131072 (one coarse bin above the 16384-candidate arena).

## Soundness controls

The CTA barriers are in the shared filtered-top-k and radix-sort helpers, outside `program.py`; the controls check
the tasks' declarations.

| Injected change | Frontier | MK |
|---|---|---|
| the candidate arena not taken | f32_plain_r2_l4096_k256 | error: a candidate store has no permission |
| the sorted values taken read-only | finalize_f32_plain_det_r2_l4096_k256 | error: the value writeback has no write permission |

## Checker cost

`COST_CASES`: float32, Plain, rows of 16384, k 256; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 4 rows | 0.15 s | 0.30 s | 0.14 s | 2.0 |
| 16 rows | 0.49 s | 0.73 s | 0.49 s | 1.5 |
| 64 rows | 1.94 s | 2.27 s | 2.17 s | 1.2 |

Exponents: MK 0.65 and 0.82, floor 0.88 and 0.99, count-only 0.88 and 1.08; MK over the floor falls with the size.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The pipeline (unified kernel then finalizer) is compared
by the original's `run_test` on the GPU; that run is pending.
<!-- /gpu -->
