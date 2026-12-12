# deepgemm_sm100_fp4_mqa_logits

Original: `tirx_kernels/ported/deepgemm/mqa_logits_fp4.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/deepgemm_sm100_fp4_mqa_logits/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepgemm_sm100_fp4_mqa_logits/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 1 |
| Launches checked | 5, slowest 0.5 s |

## Errors

### 1. untracked Q-scale tcgen05.cp for block with no KV blocks

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.2 |

MegaVerify on the original code (launch `q8_empty_even`):

```text
the give of v_4[0:1, 0:128], v_2[0:1, 0:128, 0:64], v_3[0:1, 0:128] in Task "mma_query" item [0] of CTA 0 does not happen after the asynchronous read of shared#0[189952, 189968) by tcgen05.mma/cp/shift work issued by warp 10 lane 0: give releases an access not ordered before it (givers: warp 10 lane 0, warp 10 lane 1, warp 10 lane 2, warp 10 lane 3, warp 10 lane 4, warp 10 lane 5, warp 10 lane 6, warp 10 lane 7, warp 10 lane 8, warp 10 lane 9, warp 10 lane 10, warp 10 lane 11, warp 10 lane 12, warp 10 lane 13, warp 10 lane 14, warp 10 lane 15, warp 10 lane 16, warp 10 lane 17, warp 10 lane 18, …
```

The original (−) and the repair (+):

```diff
- with txl.if_(txl.cuda.elect_sync()), txl.then_():
+ with txl.if_(txl.And(txl.cuda.elect_sync() != 0, num_kv_blocks > 0)), txl.then_():
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05 fences on tmem_full/tmem_empty handoffs | Tensor Memory ordering |
