# flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin

Original: `tirx_kernels/ported/flashinfer/fused_moe/blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 4, slowest 16.2 s |

## Errors

### 1. no tcgen05.wait::ld before accumulator release

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `one_cta_routing_tail_16_tiles`):

```text
unordered read/write on tmem#0[0, 8192) in Task "mma_output" item [0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 64))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 8 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((0, 64)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 37 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- # After the barrier, which follows the storer's read wait, each writer returns its row of the
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ # After the barrier, which follows the storer's read wait, each writer returns its row of the
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no before_thread_sync after transformed-scale tcgen05.st | Tensor Memory ordering |
| no before_thread_sync after accumulator tcgen05.ld before handoff | Tensor Memory ordering |
