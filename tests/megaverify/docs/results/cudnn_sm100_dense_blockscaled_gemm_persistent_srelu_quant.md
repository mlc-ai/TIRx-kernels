# cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant

Original: `tirx_kernels/ported/cudnn/srelu/dense_blockscaled_gemm_persistent_srelu_quant.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 3 |
| Launches checked | 32, slowest 3.7 s |

## Errors

### 1. no tcgen05.wait::ld before returning the accumulator

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.5 |

MegaVerify on the original code (launch `one_cta_t128x128_6_items`):

```text
unordered read/write on tmem#0[0, 4096) in Task "mma_output" item [0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 4 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 105 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

### 2. unguarded prob load reads past the buffer

| Kind | PTX ISA |
|---|---|
| invalid memory access | — |

MegaVerify on the original code (launch `source_cluster_cta2_4x1`):

```text
read of global#6[1536, 1540) by warp 18 lane 0 in Task "srelu_output" item [0] of CTA 3: no permission covers it (overlapping holds: none) [buffer prob, warp 18 site 164 #544]
```

The original (−) and the repair (+):

```diff
- txl.ptx.ld.global_.b32(prob_value, prob.ptr_to([prob_offset]))
+ with txl.if_(global_row < M):
+     with txl.then_():
+         txl.ptx.ld.global_.b32(prob_value, prob.ptr_to([prob_offset]))
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05 fences around the accumulator handoff | Tensor Memory ordering |
| acc_empty cross-CTA arrive/wait at CTA scope with CTA pairs | memory scope |
| cta_group::2 TMEM dealloc handshake at CTA scope across pair | memory scope |
