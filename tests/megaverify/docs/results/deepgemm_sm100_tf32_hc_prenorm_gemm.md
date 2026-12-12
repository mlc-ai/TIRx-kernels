# deepgemm_sm100_tf32_hc_prenorm_gemm

Original: `tirx_kernels/ported/deepgemm/tf32_hc_prenorm_gemm.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/deepgemm_sm100_tf32_hc_prenorm_gemm/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepgemm_sm100_tf32_hc_prenorm_gemm/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 5 |
| Launches checked | 7, slowest 1.1 s |

## Errors

### 1. no generic-to-async proxy fence before TMA reuse of input slot

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §8.6 |

MegaVerify on the original code (launch `wrap_x1_check`):

```text
asynchronous payload of shared#1[8192, 16384) through the async proxy by warp 8 lane 0 in Task "load_inputs" item [12] of CTA 1: cross-proxy handoff without a proxy fence after the take (held as v_2[0:1, 0:64, 0:64]; the take's lanes: warp 8 lane 0)
```

The original (−) and the repair (+):

```diff
- pass  # fault: generic-to-async shared proxy fence is absent
+ txl.ptx.fence.proxy.async_.shared__cta()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after MMA's cast-full wait | Tensor Memory ordering |
| no tcgen05.fence::after_thread_sync after output-ready wait | Tensor Memory ordering |
| no tcgen05.fence::after_thread_sync after cast-empty wait | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before cast-full arrival | Tensor Memory ordering |
| no before_thread_sync before barrier preceding TMEM dealloc | memory lifetime |
