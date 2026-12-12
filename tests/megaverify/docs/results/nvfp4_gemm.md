# nvfp4_gemm

Original: `tirx_kernels/gemm/nvfp4_gemm.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/nvfp4_gemm/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/nvfp4_gemm/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 4 |
| Launches checked | 8, slowest 1.3 s |

## Errors

### 1. tmem_empty released before warps 5-7 finish their tcgen05.ld

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.8.5 |

MegaVerify on the original code (launch `like1024_sms2`):

```text
tcgen05 operation of tmem#0[86016, 86080) by tcgen05 operation (issued by warp 5 lane 1) in Task "epilogue" item [0] of CTA 0: no permission covers it (overlapping holds: none)
```

The original (−) and the repair (+):

```diff
-     txl.ptx.tcgen05.wait__ld.sync.aligned()
-     txl.ptx.tcgen05.fence__before_thread_sync()
-     release_accumulator()
- for pair in range(EPI_TILE // 2):
-     _mul_f32x2_inplace(reg_f32, pair * 2, alpha_local)
- for pair in range(EPI_TILE // 2):
-     txl.ptx.cvt.rn.bf16x2.f32(
-         reg_bf16_words[pair], reg_f32[pair * 2 + 1], reg_f32[pair * 2]
-     )
- store_epi_chunk(reg_bf16_words, 0, linear_n, EPI_TILE,
-                 release=False)
+     txl.ptx.tcgen05.wait__ld.sync.aligned()
+ for pair in range(EPI_TILE // 2):
+     _mul_f32x2_inplace(reg_f32, pair * 2, alpha_local)
+ for pair in range(EPI_TILE // 2):
+     txl.ptx.cvt.rn.bf16x2.f32(
+         reg_bf16_words[pair], reg_f32[pair * 2 + 1], reg_f32[pair * 2]
+     )
+ store_epi_chunk(reg_bf16_words, 0, linear_n, EPI_TILE,
+                 release=no == MMA_N // EPI_TILE - 1)
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::before_thread_sync before the accumulator release | Tensor Memory ordering |
| no tcgen05.fence::after_thread_sync after the tmem_full and tmem_empty waits | Tensor Memory ordering |
| tmem_empty arrive from CTA 1 at .cta scope | memory scope |
| tmem_finished teardown arrive at .cta scope before the pair's dealloc | memory lifetime |
