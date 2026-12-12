# allgather_gemm

Original: `tirx_kernels/gemm/allgather_gemm.py` (https://github.com/mlc-ai/TIRx-kernels.git, `e4fde5bf`). Decomposed kernel: [`examples/allgather_gemm/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/allgather_gemm/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 1 |
| Launches checked | 9, slowest 14.1 s |

## Errors

### 1. no-op stages: CTA 1's producer contributes no ab_full arrival (parity wait two phases back)

| Kind | PTX ISA |
|---|---|
| mbarrier phase or protocol | §9.7.15.16.19 |

MegaVerify on the original code (launch `tp4_rank0_k320`):

```text
asynchronous completion on mbarrier PhysicalBarrierId { allocation_id: 1, byte_offset: 72, target_global_cta_id: 1 } joins generation 1, but no wait that consumed generation 0 happens before it: the program does not fix which generation this arrival joins
```

The original (−) and the repair (+):

```diff
- CTA1_ARRIVES = False
+ CTA1_ARRIVES = PIPE_REMAIN_NUM > 0
```

### 2. setmaxnreg per task without a warpgroup barrier between two (producer warpgroup)

| Kind | PTX ISA |
|---|---|
| instruction usage rule | §9.7.21.5 |

MegaVerify on the original code (launch `tp1_four_tasks_k512`):

```text
RegPool(MissingWarpgroupSync { wg: 2 })
```

The original (−) and the repair (+):

```diff
+ txl.cuda.warpgroup_sync(2)
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no before_thread_sync before the epilogue's out_empty arrival | Tensor Memory ordering |
