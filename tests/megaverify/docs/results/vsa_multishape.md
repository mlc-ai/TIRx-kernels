# vsa_multishape

Original: `tirx_kernels/vsa/vsa_multishape.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/vsa_multishape/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/vsa_multishape/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 12, slowest 3.8 s |

## Errors

### 1. blk64 without cross aliasing frees the S columns it loaded without tcgen05.wait::ld

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `b64_s1024_topk12_rescale_sm2`):

```text
unordered read/write on tmem#0[8192, 12288) in Task "mma" item [0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((64, 96))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 12 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 3 (Load LoadRead columns Some((64, 96)))) (strong: earlier None, this None; earlier epoch 3 seq 0, this epoch 41 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- pass
+ # Port (b64.wait_ld): the next QK overwrites the S columns this thread loaded (plan.md).
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that hand over S, P, the freed S and O | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before the arrives that free S, publish P and free O | Tensor Memory ordering |
