# flashmla_sparse_prefill_head128_small_topk_phase1

Original: `tirx_kernels/ported/flashmla/sparse_prefill_head128_small_topk_phase1.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/flashmla_sparse_prefill_head128_small_topk_phase1/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashmla_sparse_prefill_head128_small_topk_phase1/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 6 |
| Launches checked | 6, slowest 2.0 s |

## Errors

### 1. cta_group::2 TMEM deallocation without synchronizing with the peer CTA

| Kind | PTX ISA |
|---|---|
| memory lifetime | §9.7.17.7.1 |

MegaVerify on the original code (launch `one_query_topk64`):

```text
Tensor Memory lifetime: CTA 0 deallocates Tensor Memory in warp 0 before observing the completion of the tcgen05.ld work issued by warp 19 lane 12 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
- with txl.if_(warp_idx == 0), txl.then_():
-     txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](
-         txl.uint32(0), txl.uint32(512)
-     )
+ # Port: the deallocation moves after the final cluster_sync (plan.md).
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| CTA 1 arrives on CTA 0's p_empty at CTA scope | memory scope |
| CTA 1 arrives on CTA 0's so_full at CTA scope | memory scope |
| CTA 1 arrives on CTA 0's t_out_empty at CTA scope | memory scope |
| CTA 1's CLC readers release clc_empty at CTA scope | memory scope |
| no tcgen05.fence::after_thread_sync after the q_released wait | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before the t_out_empty arrival | Tensor Memory ordering |
