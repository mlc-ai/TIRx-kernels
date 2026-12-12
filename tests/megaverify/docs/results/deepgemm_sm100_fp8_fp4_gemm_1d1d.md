# deepgemm_sm100_fp8_fp4_gemm_1d1d

Original: `tirx_kernels/ported/deepgemm/_sm100_fp8_fp4_gemm_1d1d/kernel.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/deepgemm_sm100_fp8_fp4_gemm_1d1d/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepgemm_sm100_fp8_fp4_gemm_1d1d/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 23, slowest 0.8 s |

## Errors

### 1. unread SFA chunk tcgen05.cp copies unordered (effective M)

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.2 |

MegaVerify on the original code (launch `mcontig_g2_m129_psum`):

```text
unordered write/write on tmem#0[57856, 58368) in Task "mma" item [0] of CTA 0: write by tcgen05.mma/cp/shift work issued by warp 1 lane 0 (Copy CopyWrite columns Some((452, 456))) is not ordered before this tcgen05 operation (Copy CopyWrite columns Some((452, 456))) by warp 1 lane 0 (strong: earlier None, this None; earlier epoch 2 seq 0, this epoch 37 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- if False
+ if use_effective_m
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| with_sf pair handoff at CTA scope (CTA 1 -> CTA 0 MMA) | memory scope |
| tmem_empty pair handoff at CTA scope (CTA 1 -> CTA 0 MMA) | memory scope |
