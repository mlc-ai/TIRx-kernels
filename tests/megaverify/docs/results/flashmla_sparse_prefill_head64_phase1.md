# flashmla_sparse_prefill_head64_phase1

Original: `tirx_kernels/ported/flashmla/sparse_prefill_head64_phase1.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashmla_sparse_prefill_head64_phase1/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashmla_sparse_prefill_head64_phase1/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 1 |
| Launches checked | 4, slowest 2.3 s |

## Errors

### 1. no fence.proxy.async: cp.async RoPE writes before MMA read

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `dqk576_rope_topk512`):

```text
tcgen05 operation of shared#0[0, 32) through the async proxy by warp 8 lane 0 in Task "gather_qk_pv" item [0] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_14[0:64, 0:64]; the take's lanes: warp 8 lane 0)
```

The original (−) and the repair (+):

```diff
+ # Port: the loaders' cp.async writes before the MMAs read the stage (plan.md).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| TMEM dealloc without fencing other warps' last tcgen05.ld | Tensor Memory ordering |
