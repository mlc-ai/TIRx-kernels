# cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant

Original: `tirx_kernels/ported/cudnn/swiglu/dense_blockscaled_gemm_persistent_swiglu_interleaved_quant.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 3 |
| Launches checked | 36, slowest 8.5 s |

## Errors

### 1. no tcgen05.wait::ld before accumulator release

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.5 |

MegaVerify on the original code (launch `one_cta_t128x128_amax_6_items`):

```text
unordered read/write on tmem#0[0, 64) in Task "mma_output" item [0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 4 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 73 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05 fence around acc_empty/acc_full handoff | Tensor Memory ordering |
| CTA-scope acc_empty arrive across a CTA pair | memory scope |
| cta_group::2 TMEM dealloc handshake at CTA scope | memory scope |
