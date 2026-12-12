# cudnn_sm100_bsa_backward_blk128

Original: `tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_backward_sm100_blk128/kernel.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_bsa_backward_blk128/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_bsa_backward_blk128/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 9, slowest 1.6 s |

## Errors

### 1. LSE stage rewritten by a bulk copy after the compute warps' generic reads, without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `d128_sq600_skv255_kv2`):

```text
asynchronous payload of shared#0[197632, 198144) through the async proxy by warp 13 lane 0 in Task "load" item [0] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_2[197632:198144]; the take's lanes: warp 13 lane 0, warp 13 lane 1, warp 13 lane 2, warp 13 lane 3, warp 13 lane 4, warp 13 lane 5, warp 13 lane 6, warp 13 lane 7, warp 13 lane 8, warp 13 lane 9, warp 13 lane 10, warp 13 lane 11, warp 13 lane 12, warp 13 lane 13, warp 13 lane 14, warp 13 lane 15, warp 13 lane 16, warp 13 lane 17, warp 13 lane 18, warp 13 lane 19, warp 13 lane 20, warp 13 lane 21, warp 13 …
```

The original (−) and the repair (+):

```diff
+ # Port: repair: the compute warps read the previous LSE rows in the generic proxy (plan.md).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after TMEM handoff synchronization | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before TMEM handoff synchronization | Tensor Memory ordering |
