# cudnn_sm100_bsa_backward_blk64

Original: `tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_backward_sm100_blk64/kernel.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_bsa_backward_blk64/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_bsa_backward_blk64/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 7, slowest 3.3 s |

## Errors

### 1. TMEM deallocated before the last dQ MMA and the reduce warps' loads of it complete

| Kind | PTX ISA |
|---|---|
| memory lifetime | §9.7.17.5 |

MegaVerify on the original code (launch `h1_sq640_skv256_kv4`):

```text
Tensor Memory lifetime: CTA 0 deallocates Tensor Memory in warp 8 before observing the completion of the tcgen05.ld work issued by warp 1 lane 17 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
- DEALLOC_JOIN = BAR_DEALLOC
+ DEALLOC_JOIN = (BAR_DEALLOC[0], BAR_DEALLOC[1] + 128)
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after TMEM handoff waits | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before TMEM-handoff arrives | Tensor Memory ordering |
