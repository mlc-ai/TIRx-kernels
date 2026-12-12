# deepgemm_sm100_fp4_paged_mqa_logits

Original: `tirx_kernels/ported/deepgemm/paged_mqa_logits_fp4.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/deepgemm_sm100_fp4_paged_mqa_logits/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepgemm_sm100_fp4_paged_mqa_logits/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 6, slowest 0.3 s |

## Errors

### 1. no fence.proxy.async before Q TMA overwrites generically read weights

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `deep_b7_step40`):

```text
asynchronous payload of shared#0[154624, 154880) through the async proxy by warp 8 lane 0 in Task "load_query" item [3] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_6[0:1, 0:1, 0:64]; the take's lanes: warp 8 lane 0, warp 8 lane 1, warp 8 lane 2, warp 8 lane 3, warp 8 lane 4, warp 8 lane 5, warp 8 lane 6, warp 8 lane 7, warp 8 lane 8, warp 8 lane 9, warp 8 lane 10, warp 8 lane 11, warp 8 lane 12, warp 8 lane 13, warp 8 lane 14, warp 8 lane 15, warp 8 lane 16, warp 8 lane 17, warp 8 lane 18, warp 8 lane 19, warp 8 lane 20, warp 8 lane 21, warp 8 lane 22, warp 8  …
```

The original (−) and the repair (+):

```diff
+ if reuse:
+     # Port: the math threads' generic weight reads before the TMA overwrite (plan.md).
+     txl.ptx.fence.proxy.async_.shared__cta()
```
