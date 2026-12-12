# cudnn_sm100_proj_rope_mxfp8_mxfp8in

Original: `tirx_kernels/ported/cudnn/proj_rope_mxfp8/gemm_proj_rope_mxfp8_mxfp8in.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_proj_rope_mxfp8_mxfp8in/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_proj_rope_mxfp8_mxfp8in/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 1 |
| Launches checked | 1, slowest 13.9 s |

## Errors

### 1. no tcgen05.wait::ld before acc_empty arrive

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `t128_ctas26`):

```text
unordered read/write on tmem#1[0, 4096) in Task "mma" item [0] of CTA 1: read by tcgen05.ld work issued by warp 14 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 192))) by warp 26 lane 0 (reads since: tcgen05.ld work issued by warp 14 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 268 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05 fences around the accumulator handoff | Tensor Memory ordering |
